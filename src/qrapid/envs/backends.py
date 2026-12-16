"""Backend state, monitor lag, planning estimates, and chance-constraint eligibility (§7.2, §7.4, §8.2, §14.14)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from qrapid.agents.observable import BackendObs
from qrapid.core.constants import TICK_SECONDS
from qrapid.core.seeding import make_rng
from qrapid.core.types import (
    BackendSpec,
    BackendState,
    ChanceConfig,
    ExecutionRecord,
    FeedbackMask,
    Job,
    OptionEstimate,
)
from qrapid.envs.noise import (
    circuit_fidelity,
    fidelity_sigma_delta_method,
    gate_set_factor,
    normal_cdf,
    routing_overhead,
    sample_realised_fidelity,
    step_ou_drift,
    validate_provenance,
)

if TYPE_CHECKING:
    from qrapid.envs.traces import ScenarioTrace

# Depth-100 reference circuit for BackendObs (§6.2, f2q = 0.35 midpoint of §7.3 U(0.2, 0.5))
REF_CIRCUIT_N: int = 6
REF_CIRCUIT_DEPTH: int = 100
REF_CIRCUIT_F2Q: float = 0.35
REF_CIRCUIT_N2Q: int = round(REF_CIRCUIT_F2Q * REF_CIRCUIT_DEPTH * REF_CIRCUIT_N / 2.0)  # 105
REF_CIRCUIT_N1Q: int = REF_CIRCUIT_DEPTH * REF_CIRCUIT_N - 2 * REF_CIRCUIT_N2Q  # 390
REF_CIRCUIT_SHOTS: int = 4096


def load_catalog(path: str | Path) -> list[BackendSpec]:
    """Load backend catalogue YAML and validate provenance labels on every entry (§8.1)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    specs: list[BackendSpec] = []
    for item in raw.get("backends", []):
        spec = BackendSpec(
            name=str(item["name"]),
            kind=item["kind"],
            n_qubits=int(item["n_qubits"]),
            slots=int(item["slots"]),
            topology=item["topology"],
            native_2q=item["native_2q"],
            p1q=float(item["p1q"]),
            p2q=float(item["p2q"]),
            p_ro=float(item["p_ro"]),
            max_depth=int(item["max_depth"]) if item.get("max_depth") is not None else None,
            t_shot_s=float(item["t_shot_s"]),
            price_per_s=float(item["price_per_s"]),
            energy_per_s=float(item["energy_per_s"]),
            op_cost_per_s=float(item["op_cost_per_s"]),
            prov_cost_per_tick=float(item["prov_cost_per_tick"]),
            recal_period_ticks=int(item["recal_period_ticks"]),
            drift_theta=float(item["drift_theta"]),
            drift_sigma=float(item["drift_sigma"]),
            exec_sigma=float(item["exec_sigma"]),
            queue_sigma_obs=float(item["queue_sigma_obs"]),
            ext_load_rate=float(item["ext_load_rate"]),
            ext_dur_mean=float(item["ext_dur_mean"]),
            mtbf_ticks=float(item["mtbf_ticks"]) if item.get("mtbf_ticks") is not None else None,
            mttr_ticks=float(item["mttr_ticks"]) if item.get("mttr_ticks") is not None else None,
            provenance=dict(item.get("provenance", {})),
        )
        validate_provenance(spec)
        specs.append(spec)
    return specs


def _init_backend_state(spec: BackendSpec, err_rel_sigma: float = 0.05) -> BackendState:
    return BackendState(
        spec=spec,
        p1q_true=spec.p1q,
        p2q_true=spec.p2q,
        p_ro_true=spec.p_ro,
        available=True,
        price_mult=1.0,
        provisioned=True,
        slot_free_at=[0.0] * spec.slots,
        ext_backlog_ticks=0.0,
        p1q_est=spec.p1q,
        p2q_est=spec.p2q,
        p_ro_est=spec.p_ro,
        err_rel_sigma=err_rel_sigma,
        queue_est_ticks=0.0,
        queue_sigma_ticks=max(0.01, spec.queue_sigma_obs),
        price_est=1.0,
    )


def estimate_option_from_state(
    state: BackendState,
    job: Job,
    now: int,
    opt_latency_s: float = 0.0,
    *,
    backend_idx: int = 0,
    chance: ChanceConfig | None = None,
    feedback_mask: FeedbackMask | None = None,
    energy_price: float = 0.10,
    extra_wait_ticks: float = 0.0,
    check_provisioned: bool = True,
    check_available: bool = True,
) -> OptionEstimate | None:
    """Evaluate §7.4 hard checks and §5.2 chance-constrained OptionEstimate from BackendState."""
    spec = state.spec
    if check_provisioned and not state.provisioned:
        return None
    if check_available and not state.available:
        return None
    if job.n_qubits > spec.n_qubits:
        return None
    if spec.max_depth is not None and job.depth > spec.max_depth:
        return None
    if spec.kind == "classical" and not (job.classical_ok and job.n_qubits <= 12):
        return None

    monitor_on = feedback_mask is None or feedback_mask.monitor
    p1q_obs = state.p1q_est if monitor_on else spec.p1q
    p2q_obs = state.p2q_est if monitor_on else spec.p2q
    pro_obs = state.p_ro_est if monitor_on else spec.p_ro
    err_sig = state.err_rel_sigma if monitor_on else 0.0
    wait_obs = state.queue_est_ticks if monitor_on else 0.0
    wait_ticks = wait_obs + max(0.0, extra_wait_ticks)
    q_sigma = state.queue_sigma_ticks if monitor_on else spec.queue_sigma_obs
    price_mult_obs = state.price_est if monitor_on else 1.0

    # Execution time distribution: tau ~ LogNormal(0, exec_sigma)
    base_exec_s = float(job.shots) * spec.t_shot_s * (1.0 + float(job.depth) / 200.0)
    if spec.exec_sigma > 0.0:
        exp_half = math.exp(0.5 * spec.exec_sigma**2)
        mean_exec_s = base_exec_s * exp_half
        std_exec_s = mean_exec_s * math.sqrt(max(0.0, math.exp(spec.exec_sigma**2) - 1.0))
    else:
        mean_exec_s = base_exec_s
        std_exec_s = 0.0

    exec_ticks = mean_exec_s / float(TICK_SECONDS)
    exec_sigma_ticks = std_exec_s / float(TICK_SECONDS)

    client_cost = mean_exec_s * spec.price_per_s * price_mult_obs
    if client_cost > job.budget:
        return None

    completion_tick = float(now) + wait_ticks + float(opt_latency_s) / float(TICK_SECONDS) + exec_ticks
    completion_sigma = math.sqrt(q_sigma**2 + exec_sigma_ticks**2)
    if completion_sigma > 0.0:
        p_late = 1.0 - normal_cdf((float(job.deadline_tick) - completion_tick) / completion_sigma)
    else:
        p_late = 1.0 if completion_tick > float(job.deadline_tick) else 0.0

    rho = routing_overhead(spec.topology, job.n_qubits, spec.n_qubits)
    kappa_g = gate_set_factor(spec)
    est_fidelity = circuit_fidelity(
        n_qubits=job.n_qubits,
        n_1q=job.n_1q,
        n_2q=job.n_2q,
        depth=job.depth,
        p1q=p1q_obs,
        p2q=p2q_obs,
        p_ro=pro_obs,
        rho=rho,
        kappa_g=kappa_g,
        max_depth=spec.max_depth,
    )
    fid_sigma = fidelity_sigma_delta_method(
        n_qubits=job.n_qubits,
        n_1q=job.n_1q,
        n_2q=job.n_2q,
        depth=job.depth,
        p1q=p1q_obs,
        p2q=p2q_obs,
        p_ro=pro_obs,
        rho=rho,
        kappa_g=kappa_g,
        err_rel_sigma=err_sig,
        max_depth=spec.max_depth,
    )
    if fid_sigma > 0.0:
        p_fid = normal_cdf((job.min_fidelity - est_fidelity) / fid_sigma)
    else:
        p_fid = 1.0 if est_fidelity < job.min_fidelity else 0.0

    base_cost = base_exec_s * spec.price_per_s * price_mult_obs
    if spec.exec_sigma > 0.0 and base_cost > 0.0:
        ratio = max(1e-12, job.budget / base_cost)
        p_budget = 1.0 - normal_cdf(math.log(ratio) / spec.exec_sigma)
    else:
        p_budget = 1.0 if base_cost > job.budget else 0.0

    p_viol = 1.0 - (1.0 - p_late) * (1.0 - p_fid) * (1.0 - p_budget)

    if chance is not None and chance.enabled:
        if p_late > chance.tau_late or p_fid > chance.tau_fid or p_budget > chance.tau_budget:
            return None

    energy = mean_exec_s * spec.energy_per_s
    op_cost = mean_exec_s * spec.op_cost_per_s + energy_price * energy
    provider_profit = client_cost - op_cost
    free_slots_now = sum(1 for t in state.slot_free_at if t <= float(now))
    free_slots_after = max(0, free_slots_now - 1)

    return OptionEstimate(
        backend_idx=backend_idx,
        exec_ticks=exec_ticks,
        exec_sigma_ticks=exec_sigma_ticks,
        wait_ticks=wait_ticks,
        completion_tick=completion_tick,
        completion_sigma=completion_sigma,
        client_cost=client_cost,
        energy=energy,
        est_fidelity=est_fidelity,
        fid_sigma=fid_sigma,
        p_late=p_late,
        p_fid=p_fid,
        p_budget=p_budget,
        p_viol=p_viol,
        op_cost=op_cost,
        provider_profit=provider_profit,
        free_slots_after=free_slots_after,
    )


class BackendModel:
    """Dynamic backend simulator with OU drift, outages, price noise, and lagged monitor (§8.2, §14.14)."""

    def __init__(
        self,
        spec: BackendSpec,
        rng: np.random.Generator,
        *,
        err_rel_sigma: float = 0.05,
        energy_price: float = 0.10,
    ) -> None:
        validate_provenance(spec)
        self.spec = spec
        self.rng = rng
        self.err_rel_sigma = float(err_rel_sigma)
        self.energy_price = float(energy_price)
        self.state = _init_backend_state(spec, err_rel_sigma=self.err_rel_sigma)

        # Hidden per-slot external-busy finish ticks (drains at spec.slots rate; never exposed to agents)
        self._ext_slot_free_at: list[float] = [0.0] * spec.slots

        # 1-tick lag buffers for monitor observations (§8.2)
        self._prev_true_errs: tuple[float, float, float] = (spec.p1q, spec.p2q, spec.p_ro)
        self._prev_true_wait: float = 0.0
        self._prev_price_mult: float = 1.0

    def reset(self) -> None:
        self.state = _init_backend_state(self.spec, err_rel_sigma=self.err_rel_sigma)
        self._ext_slot_free_at = [0.0] * self.spec.slots
        self._prev_true_errs = (self.spec.p1q, self.spec.p2q, self.spec.p_ro)
        self._prev_true_wait = 0.0
        self._prev_price_mult = 1.0

    def _true_wait_ticks(self, now: int) -> float:
        slot_waits = [
            max(0.0, max(s_q, s_ext) - float(now))
            for s_q, s_ext in zip(self.state.slot_free_at, self._ext_slot_free_at)
        ]
        return min(slot_waits) if slot_waits else 0.0

    def step(self, tick: int, trace: ScenarioTrace, idx: int) -> None:
        """Advance hidden truth and lagged monitor estimates by one tick using trace exogenous events."""
        # Snapshot tick-1 truth for 1-tick lagged monitor
        self._prev_true_errs = (self.state.p1q_true, self.state.p2q_true, self.state.p_ro_true)
        self._prev_true_wait = self._true_wait_ticks(max(0, tick - 1))
        self._prev_price_mult = self.state.price_mult

        # Outage status
        is_down = any(b == idx and s <= tick < e for b, s, e in trace.outages)
        self.state.available = not is_down

        # Price multiplier
        if tick < trace.price_path.shape[0]:
            self.state.price_mult = float(trace.price_path[tick, idx])

        # Hidden external backlog distributed across physical slots (drains at spec.slots rate, no double-count)
        ext_arr = float(trace.ext_load[tick, idx]) if tick < trace.ext_load.shape[0] else 0.0
        if ext_arr > 0.0 and self._ext_slot_free_at:
            mean_dur = max(0.1, float(self.spec.ext_dur_mean))
            n_chunks = max(1, min(self.spec.slots * 8, int(round(ext_arr / mean_dur))))
            chunk_dur = ext_arr / float(n_chunks)
            for _ in range(n_chunks):
                s_idx = min(
                    range(self.spec.slots),
                    key=lambda s: max(float(tick), self._ext_slot_free_at[s]),
                )
                base_free = max(float(tick), self._ext_slot_free_at[s_idx])
                self._ext_slot_free_at[s_idx] = base_free + chunk_dur

        rem_ext_per_slot = [max(0.0, t - float(tick)) for t in self._ext_slot_free_at]
        self.state.ext_backlog_ticks = (
            sum(rem_ext_per_slot) / float(len(rem_ext_per_slot)) if rem_ext_per_slot else 0.0
        )

        # OU calibration drift + periodic recalibration sawtooth (§8.2)
        params = trace.scenario_params
        degrad_active = (
            params.get("degrad_backend") == idx
            and tick >= int(params.get("degrad_start", 10**9))
        )
        degrad_mult = float(params.get("degrad_mult", 1.0)) if degrad_active else 1.0
        drift_accel = float(params.get("drift_accel", 1.0)) if degrad_active else 1.0

        z = trace.drift_noise[tick, idx] if tick < trace.drift_noise.shape[0] else np.zeros(3)
        recal = max(1, self.spec.recal_period_ticks)
        tick_in_cycle = tick % recal

        self.state.p1q_true = step_ou_drift(
            self.state.p1q_true,
            self.spec.p1q,
            self.spec.drift_theta,
            self.spec.drift_sigma * drift_accel,
            float(z[0]),
            tick_in_cycle,
            recal,
            degrad_mult=degrad_mult,
        )
        self.state.p2q_true = step_ou_drift(
            self.state.p2q_true,
            self.spec.p2q,
            self.spec.drift_theta,
            self.spec.drift_sigma * drift_accel,
            float(z[1]),
            tick_in_cycle,
            recal,
            degrad_mult=degrad_mult,
        )
        self.state.p_ro_true = step_ou_drift(
            self.state.p_ro_true,
            self.spec.p_ro,
            self.spec.drift_theta,
            self.spec.drift_sigma * drift_accel,
            float(z[2]),
            tick_in_cycle,
            recal,
            degrad_mult=degrad_mult,
        )

        # Monitor updates: 1-tick lagged with log-normal / normal observation noise (§8.2)
        p1_prev, p2_prev, pr_prev = self._prev_true_errs
        self.state.p1q_est = (
            min(0.5, p1_prev * math.exp(float(self.rng.normal(0.0, self.err_rel_sigma))))
            if p1_prev > 0.0
            else 0.0
        )
        self.state.p2q_est = (
            min(0.5, p2_prev * math.exp(float(self.rng.normal(0.0, self.err_rel_sigma))))
            if p2_prev > 0.0
            else 0.0
        )
        self.state.p_ro_est = (
            min(0.5, pr_prev * math.exp(float(self.rng.normal(0.0, self.err_rel_sigma))))
            if pr_prev > 0.0
            else 0.0
        )

        q_noise = 1.0 + float(self.rng.normal(0.0, self.spec.queue_sigma_obs))
        self.state.queue_est_ticks = max(0.0, self._prev_true_wait * q_noise)
        self.state.queue_sigma_ticks = max(0.01, self.spec.queue_sigma_obs * max(1.0, self.state.queue_est_ticks))
        self.state.price_est = self._prev_price_mult

    def observe(self, feedback_mask: FeedbackMask | None = None) -> tuple[float, float, float, float]:
        """Return monitor error-rate and queue estimates (or nominal values when masked) (§14.14)."""
        if feedback_mask is not None and not feedback_mask.monitor:
            return (self.spec.p1q, self.spec.p2q, self.spec.p_ro, 0.0)
        return (
            self.state.p1q_est,
            self.state.p2q_est,
            self.state.p_ro_est,
            self.state.queue_est_ticks,
        )

    def to_backend_obs(self, now_tick: int, feedback_mask: FeedbackMask | None = None) -> BackendObs:
        """Build observable BackendObs with zero hidden truth (§6.2, §14.9)."""
        monitor_on = feedback_mask is None or feedback_mask.monitor
        p1q_o, p2q_o, pro_o, q_o = self.observe(feedback_mask)
        err_sig = self.state.err_rel_sigma if monitor_on else 0.0
        q_sig = self.state.queue_sigma_ticks if monitor_on else self.spec.queue_sigma_obs
        price_o = self.state.price_est if monitor_on else 1.0

        # Depth-100 reference circuit for backend observation slots (§6.2)
        rho_ref = routing_overhead(self.spec.topology, REF_CIRCUIT_N, self.spec.n_qubits)
        kg_ref = gate_set_factor(self.spec)
        f_ref = circuit_fidelity(
            n_qubits=REF_CIRCUIT_N,
            n_1q=REF_CIRCUIT_N1Q,
            n_2q=REF_CIRCUIT_N2Q,
            depth=REF_CIRCUIT_DEPTH,
            p1q=p1q_o,
            p2q=p2q_o,
            p_ro=pro_o,
            rho=rho_ref,
            kappa_g=kg_ref,
            max_depth=self.spec.max_depth,
        )
        f_sig = fidelity_sigma_delta_method(
            n_qubits=REF_CIRCUIT_N,
            n_1q=REF_CIRCUIT_N1Q,
            n_2q=REF_CIRCUIT_N2Q,
            depth=REF_CIRCUIT_DEPTH,
            p1q=p1q_o,
            p2q=p2q_o,
            p_ro=pro_o,
            rho=rho_ref,
            kappa_g=kg_ref,
            err_rel_sigma=err_sig,
            max_depth=self.spec.max_depth,
        )
        exec_ref = float(REF_CIRCUIT_SHOTS) * self.spec.t_shot_s * (1.0 + float(REF_CIRCUIT_DEPTH) / 200.0)
        energy_ref = exec_ref * self.spec.energy_per_s
        free_slots = sum(1 for t in self.state.slot_free_at if t <= float(now_tick))

        return BackendObs(
            free_slots_frac=float(free_slots) / float(max(1, self.spec.slots)),
            f_ref_est=f_ref,
            f_sigma=f_sig,
            available=self.state.available,
            queue_est=q_o,
            queue_sigma=q_sig,
            price_est=price_o,
            exec_ref=exec_ref,
            energy_ref=energy_ref,
            provisioned=self.state.provisioned,
        )

    def estimate(
        self,
        job: Job,
        now: int,
        opt_latency_s: float = 0.0,
        *,
        backend_idx: int = 0,
        chance: ChanceConfig | None = None,
        feedback_mask: FeedbackMask | None = None,
        extra_wait_ticks: float = 0.0,
    ) -> OptionEstimate | None:
        """Return OptionEstimate if hard & chance constraints pass, else None (§14.14)."""
        return estimate_option_from_state(
            self.state,
            job,
            now,
            opt_latency_s,
            backend_idx=backend_idx,
            chance=chance,
            feedback_mask=feedback_mask,
            energy_price=self.energy_price,
            extra_wait_ticks=extra_wait_ticks,
        )

    def commit(self, job: Job, start: float, noise_seed: int) -> ExecutionRecord:
        """Execute job on earliest free physical slot using hidden true noise & execution variance (§8.2, §14.14)."""
        rng_exec = make_rng(noise_seed)
        slot_idx = min(
            range(self.spec.slots),
            key=lambda s: max(float(start), self.state.slot_free_at[s], self._ext_slot_free_at[s]),
        )
        actual_start = max(float(start), self.state.slot_free_at[slot_idx], self._ext_slot_free_at[slot_idx])

        tau = math.exp(float(rng_exec.normal(0.0, self.spec.exec_sigma))) if self.spec.exec_sigma > 0.0 else 1.0
        base_exec_s = float(job.shots) * self.spec.t_shot_s * (1.0 + float(job.depth) / 200.0)
        exec_s = base_exec_s * tau
        exec_ticks = exec_s / float(TICK_SECONDS)
        end_tick = actual_start + exec_ticks
        self.state.slot_free_at[slot_idx] = end_tick

        client_cost = exec_s * self.spec.price_per_s * self.state.price_mult
        rho = routing_overhead(self.spec.topology, job.n_qubits, self.spec.n_qubits)
        kappa_g = gate_set_factor(self.spec)
        f_true = circuit_fidelity(
            n_qubits=job.n_qubits,
            n_1q=job.n_1q,
            n_2q=job.n_2q,
            depth=job.depth,
            p1q=self.state.p1q_true,
            p2q=self.state.p2q_true,
            p_ro=self.state.p_ro_true,
            rho=rho,
            kappa_g=kappa_g,
            max_depth=self.spec.max_depth,
        )
        realised_fid = sample_realised_fidelity(f_true, job.shots, rng_exec)

        late = end_tick > float(job.deadline_tick)
        bad_fid = realised_fid < job.min_fidelity
        over_budget = client_cost > job.budget
        violated = bool(late or bad_fid or over_budget)
        if late:
            cause = "late"
        elif bad_fid:
            cause = "fidelity"
        elif over_budget:
            cause = "budget"
        else:
            cause = "none"

        return ExecutionRecord(
            job_id=job.job_id,
            backend_idx=0,  # caller sets global backend_idx
            start_tick=actual_start,
            end_tick=end_tick,
            client_cost=client_cost,
            realised_fidelity=realised_fid,
            violated=violated,
            cause=cause,
        )
