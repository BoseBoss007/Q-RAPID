"""QaaSSimulator discrete-time simulation engine and calibration routines (§5.4, §7, §14.5)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from qrapid.agents.observable import ContextObs, ObservableState, WorkloadObs
from qrapid.core.constants import HORIZON_TICKS, TICK_SECONDS
from qrapid.core.errors import ContractError
from qrapid.core.seeding import derive_seed, make_rng
from qrapid.core.types import (
    BackendSpec,
    BackendState,
    ChanceConfig,
    ExecutionRecord,
    FeedbackMask,
    Job,
    OptionEstimate,
    SolverTelemetry,
)
from qrapid.envs.backends import BackendModel
from qrapid.envs.traces import ScenarioTrace, generate_trace


@dataclass
class TickSummary:
    """Single-tick simulator outcomes and accounting (§5.4, §14.5)."""

    tick: int
    n_arrived: int
    n_completed: int
    n_expired: int
    n_deferred: int
    n_viol_late: int
    n_viol_fid: int
    n_viol_budget: int
    n_viol_expired: int
    revenue: float
    op_cost: float
    prov_cost: float
    refund: float
    profit: float
    client_cost_net_sum: float
    latency_norm_sum: float
    quality_loss_sum: float
    energy_sum: float
    busy_slot_ticks: float
    prov_slot_ticks: float
    sla_pred_sum: float
    sla_real_sum: float
    brier_terms: list[tuple[float, int]]
    opt_latency_ticks: float


@dataclass
class _InFlightJob:
    job: Job
    record: ExecutionRecord
    p_viol_pred: float
    op_cost: float
    energy: float


class QaaSSimulator:
    """Discrete-time QaaS cloud simulator (1 tick = 60 simulated seconds) (§7, §14.5)."""

    def __init__(
        self,
        trace: ScenarioTrace,
        catalog: list[BackendSpec],
        feedback_mask: FeedbackMask | None = None,
        *,
        refund_fraction: float = 0.5,
        energy_price: float = 0.10,
        chance: ChanceConfig | None = None,
        arrival_rate_ref: float = 1.5,
        budget_ref: float = 100.0,
    ) -> None:
        self.trace = trace
        self.catalog = list(catalog)
        self.feedback_mask = feedback_mask
        self.refund_fraction = float(refund_fraction)
        self.energy_price = float(energy_price)
        self.chance = chance if chance is not None else ChanceConfig()
        self.horizon_ticks = int(trace.scenario_params.get("horizon_ticks", trace.price_path.shape[0] or HORIZON_TICKS))
        self._arrival_rate_ref = max(1e-6, float(arrival_rate_ref))
        self._budget_ref = max(1e-6, float(budget_ref))

        self._models: list[BackendModel] = []
        self._now_tick: int = 0
        self._queue: list[Job] = []
        self._executing: list[_InFlightJob] = []
        self._completed: list[ExecutionRecord] = []
        self._expired: list[Job] = []
        self._total_arrived: int = 0
        self._arrived_this_tick: int = 0
        self._prov_cost_this_tick: float = 0.0
        self._prov_applied_this_tick: bool = False
        self._opt_latency_this_tick: float = 0.0

        # Observable EMAs (alpha = 0.1)
        self._arrival_rate_ema: float = 0.0
        self._sla_viol_ema: float = 0.0
        self._util_ema: float = 0.0
        self._deferral_ema: float = 0.0
        self._telemetry = SolverTelemetry(
            fallback_rate_ema=0.0,
            p_alloc_feas_ema=1.0,
            opt_latency_ema_ticks=0.0,
            gap_vs_greedy_ema=0.0,
            last_route=0,
            last_budget=1,
        )

    @property
    def now(self) -> int:
        return self._now_tick

    @property
    def done(self) -> bool:
        return self._now_tick >= self.horizon_ticks

    @property
    def total_arrived(self) -> int:
        return self._total_arrived

    @property
    def completed_records(self) -> list[ExecutionRecord]:
        return list(self._completed)

    @property
    def expired_jobs(self) -> list[Job]:
        return list(self._expired)

    @property
    def executing_count(self) -> int:
        return len(self._executing)

    def update_telemetry(self, telemetry: SolverTelemetry) -> None:
        """Update observable solver telemetry from the orchestrator."""
        self._telemetry = telemetry

    def reset(self) -> ObservableState:
        """Reset simulator state and ingest tick-0 arrivals."""
        self._now_tick = 0
        self._queue = []
        self._executing = []
        self._completed = []
        self._expired = []
        self._total_arrived = 0
        self._prov_cost_this_tick = 0.0
        self._prov_applied_this_tick = False
        self._opt_latency_this_tick = 0.0
        self._arrival_rate_ema = 0.0
        self._sla_viol_ema = 0.0
        self._util_ema = 0.0
        self._deferral_ema = 0.0
        self._telemetry = SolverTelemetry(
            fallback_rate_ema=0.0,
            p_alloc_feas_ema=1.0,
            opt_latency_ema_ticks=0.0,
            gap_vs_greedy_ema=0.0,
            last_route=0,
            last_budget=1,
        )

        self._models = [
            BackendModel(
                spec,
                make_rng(derive_seed(self.trace.seed, "monitor", idx)),
                energy_price=self.energy_price,
            )
            for idx, spec in enumerate(self.catalog)
        ]
        # Apply tick-0 trace exogenous conditions
        for idx, model in enumerate(self._models):
            model.step(0, self.trace, idx)

        tick0 = list(self.trace.arrivals.get(0, []))
        self._queue.extend(tick0)
        self._total_arrived += len(tick0)
        self._arrived_this_tick = len(tick0)
        self._arrival_rate_ema = float(len(tick0))
        return self.observable_state()

    def queue(self) -> list[Job]:
        """Return shallow copy of current queued jobs."""
        return list(self._queue)

    def backend_states(self) -> list[BackendState]:
        """Return backend states (contains hidden truth; for env/planning code only, NEVER agents)."""
        return [m.state for m in self._models]

    def backend_models(self) -> list[BackendModel]:
        """Return backend models (for env/planning code only, NEVER agents)."""
        return list(self._models)

    def apply_provisioning(self, active: np.ndarray) -> float:
        """Apply boolean/binary provisioning mask across backends and return provisioning cost this tick."""
        arr = np.asarray(active, dtype=bool)
        if arr.shape != (len(self._models),):
            raise ContractError(
                f"Provisioning mask shape {arr.shape} != ({len(self._models)},)"
            )
        active_backends = {item.record.backend_idx for item in self._executing}
        prov_cost = 0.0
        for idx, (flag, model) in enumerate(zip(arr, self._models)):
            # A backend with in-flight executing jobs remains provisioned until those jobs finish
            model.state.provisioned = bool(flag) or (idx in active_backends)
            if model.state.provisioned:
                prov_cost += model.spec.prov_cost_per_tick
        self._prov_cost_this_tick = float(prov_cost)
        self._prov_applied_this_tick = True
        return float(prov_cost)

    def eligible_for_job(
        self,
        job: Job,
        opt_latency_s: float = 0.0,
        chance: ChanceConfig | None = None,
        extra_wait_by_backend: dict[int, float] | None = None,
    ) -> list[OptionEstimate]:
        """Evaluate §7.4 + §5.2 eligibility for a single job across all backends."""
        ch = self.chance if chance is None else chance
        opts: list[OptionEstimate] = []
        for idx, model in enumerate(self._models):
            extra = float(extra_wait_by_backend.get(idx, 0.0)) if extra_wait_by_backend else 0.0
            est = model.estimate(
                job,
                self._now_tick,
                opt_latency_s,
                backend_idx=idx,
                chance=ch,
                feedback_mask=self.feedback_mask,
                extra_wait_ticks=extra,
            )
            if est is not None:
                opts.append(est)
        return opts

    def execute(
        self,
        assignments: list[tuple[Job, int]],
        dispatch_delay_ticks: float = 0.0,
    ) -> list[ExecutionRecord]:
        """Dispatch assigned (Job, backend_idx) pairs onto backends (§14.5)."""
        self._opt_latency_this_tick = float(max(0.0, dispatch_delay_ticks))
        dispatched_ids = {j.job_id for j, _ in assignments}
        if len(dispatched_ids) != len(assignments):
            raise ContractError("Duplicate job in assignments list.")

        queue_by_id = {j.job_id: j for j in self._queue}
        for job, _ in assignments:
            if job.job_id not in queue_by_id:
                raise ContractError(f"Job {job.job_id} is not in simulator queue.")

        # Verify per-round slot capacity, backend validity, and structural compatibility before committing
        round_counts: dict[int, int] = {}
        for job, b_idx in assignments:
            if not (0 <= b_idx < len(self._models)):
                raise ContractError(f"Invalid backend_idx {b_idx}.")
            model = self._models[b_idx]
            spec = model.spec
            if not model.state.provisioned or not model.state.available:
                raise ContractError(f"Backend {b_idx} ({spec.name}) is not provisioned/available.")
            if job.n_qubits > spec.n_qubits:
                raise ContractError(
                    f"Job {job.job_id} ({job.n_qubits}q) exceeds backend {spec.name} ({spec.n_qubits}q)."
                )
            if spec.max_depth is not None and job.depth > spec.max_depth:
                raise ContractError(
                    f"Job {job.job_id} depth {job.depth} exceeds backend {spec.name} max_depth {spec.max_depth}."
                )
            if spec.kind == "classical" and not (job.classical_ok and job.n_qubits <= 12):
                raise ContractError(
                    f"Job {job.job_id} is not eligible for classical backend {spec.name}."
                )
            round_counts[b_idx] = round_counts.get(b_idx, 0) + 1
            if round_counts[b_idx] > spec.slots:
                raise ContractError(
                    f"Backend {b_idx} ({spec.name}) assigned {round_counts[b_idx]} jobs > {spec.slots} slots."
                )

        records: list[ExecutionRecord] = []
        start_base = float(self._now_tick) + self._opt_latency_this_tick
        opt_lat_s = self._opt_latency_this_tick * float(TICK_SECONDS)

        for job, b_idx in assignments:
            model = self._models[b_idx]
            est = model.estimate(
                job,
                self._now_tick,
                opt_lat_s,
                backend_idx=b_idx,
                chance=ChanceConfig(enabled=False),
                feedback_mask=self.feedback_mask,
            )
            p_viol_pred = est.p_viol if est is not None else 1.0
            noise_seed = derive_seed(self.trace.exec_noise_seed, job.job_id, b_idx)
            rec = model.commit(job, start=start_base, noise_seed=noise_seed)
            rec = ExecutionRecord(
                job_id=rec.job_id,
                backend_idx=b_idx,
                start_tick=rec.start_tick,
                end_tick=rec.end_tick,
                client_cost=rec.client_cost,
                realised_fidelity=rec.realised_fidelity,
                violated=rec.violated,
                cause=rec.cause,
            )
            exec_s = max(0.0, (rec.end_tick - rec.start_tick) * float(TICK_SECONDS))
            energy = exec_s * model.spec.energy_per_s
            op_cost = exec_s * model.spec.op_cost_per_s + self.energy_price * energy
            self._executing.append(
                _InFlightJob(
                    job=job,
                    record=rec,
                    p_viol_pred=p_viol_pred,
                    op_cost=op_cost,
                    energy=energy,
                )
            )
            records.append(rec)

        # Remove dispatched jobs from queue
        self._queue = [j for j in self._queue if j.job_id not in dispatched_ids]
        return records

    def _can_finish_before_deadline_if_idle(self, job: Job, from_tick: int) -> bool:
        """Check whether at least one catalogue-compatible backend could finish job by deadline if idle (§7.7).

        Uses nominal catalogue pricing (price_mult = 1.0) and unperturbed execution duration (tau = 1.0)
        so temporary price shocks do not spuriously expire nominally affordable queued jobs, while jobs
        whose nominal execution cost exceeds budget on every compatible backend expire immediately.
        """
        for spec in self.catalog:
            if job.n_qubits > spec.n_qubits:
                continue
            if spec.max_depth is not None and job.depth > spec.max_depth:
                continue
            if spec.kind == "classical" and not (job.classical_ok and job.n_qubits <= 12):
                continue
            nominal_exec_s = float(job.shots) * spec.t_shot_s * (1.0 + float(job.depth) / 200.0)
            nominal_cost = nominal_exec_s * spec.price_per_s
            if nominal_cost > job.budget:
                continue
            if float(from_tick) + nominal_exec_s / float(TICK_SECONDS) <= float(job.deadline_tick):
                return True
        return False

    def advance(self) -> TickSummary:
        """Advance simulation by one tick, settle completed/expired jobs, and ingest next arrivals (§14.5)."""
        if self.done:
            raise ContractError("Cannot advance simulator past horizon_ticks.")

        cur_tick = self._now_tick
        next_tick = cur_tick + 1

        if not self._prov_applied_this_tick:
            self._prov_cost_this_tick = sum(
                m.spec.prov_cost_per_tick for m in self._models if m.state.provisioned
            )
        prov_cost = self._prov_cost_this_tick
        prov_slot_ticks = float(sum(m.spec.slots for m in self._models if m.state.provisioned))

        # Busy slot ticks over [cur_tick, next_tick)
        busy_slot_ticks = 0.0
        for item in self._executing:
            overlap = max(0.0, min(item.record.end_tick, float(next_tick)) - max(item.record.start_tick, float(cur_tick)))
            busy_slot_ticks += overlap

        # Complete jobs finishing at or before next_tick
        still_executing: list[_InFlightJob] = []
        completed_now: list[_InFlightJob] = []
        for item in self._executing:
            if item.record.end_tick <= float(next_tick):
                completed_now.append(item)
                self._completed.append(item.record)
            else:
                still_executing.append(item)
        self._executing = still_executing

        # Expire queued jobs that can no longer finish by deadline even on an idle compatible backend (§7.7)
        still_queued: list[Job] = []
        expired_now: list[Job] = []
        for job in self._queue:
            if not self._can_finish_before_deadline_if_idle(job, next_tick):
                expired_now.append(job)
                self._expired.append(job)
            else:
                still_queued.append(job)
        self._queue = still_queued
        n_deferred = len(self._queue)

        revenue = 0.0
        op_cost = 0.0
        refund = 0.0
        energy_sum = 0.0
        client_cost_net_sum = 0.0
        latency_norm_sum = 0.0
        quality_loss_sum = 0.0
        sla_pred_sum = 0.0
        sla_real_sum = 0.0
        brier_terms: list[tuple[float, int]] = []
        n_viol_late = 0
        n_viol_fid = 0
        n_viol_budget = 0

        for item in completed_now:
            rec = item.record
            job = item.job
            revenue += rec.client_cost
            op_cost += item.op_cost
            energy_sum += item.energy
            job_refund = self.refund_fraction * rec.client_cost if rec.violated else 0.0
            refund += job_refund
            client_cost_net_sum += (rec.client_cost - job_refund) / max(1e-9, job.budget)
            denom_span = max(1.0, float(job.deadline_tick - job.arrival_tick))
            latency_norm_sum += min(2.0, max(0.0, (rec.end_tick - float(job.arrival_tick)) / denom_span))
            quality_loss_sum += max(0.0, 1.0 - rec.realised_fidelity)
            sla_pred_sum += 1.0 - item.p_viol_pred
            sla_real = 0.0 if rec.violated else 1.0
            sla_real_sum += sla_real
            brier_terms.append((item.p_viol_pred, 1 if rec.violated else 0))
            if rec.cause == "late":
                n_viol_late += 1
            elif rec.cause == "fidelity":
                n_viol_fid += 1
            elif rec.cause == "budget":
                n_viol_budget += 1

        n_viol_expired = len(expired_now)
        profit = revenue - op_cost - prov_cost - refund

        # Update observable EMAs
        alpha_ema = 0.1
        n_resolved = len(completed_now) + n_viol_expired
        viol_rate_t = (
            float(n_viol_late + n_viol_fid + n_viol_budget + n_viol_expired) / float(n_resolved)
            if n_resolved > 0
            else 0.0
        )
        util_t = min(1.0, busy_slot_ticks / prov_slot_ticks) if prov_slot_ticks > 0.0 else 0.0
        def_rate_t = float(n_deferred) / float(max(1, n_deferred + len(completed_now)))
        self._sla_viol_ema = (1.0 - alpha_ema) * self._sla_viol_ema + alpha_ema * viol_rate_t
        self._util_ema = (1.0 - alpha_ema) * self._util_ema + alpha_ema * util_t
        self._deferral_ema = (1.0 - alpha_ema) * self._deferral_ema + alpha_ema * def_rate_t

        summary = TickSummary(
            tick=cur_tick,
            n_arrived=self._arrived_this_tick,
            n_completed=len(completed_now),
            n_expired=n_viol_expired,
            n_deferred=n_deferred,
            n_viol_late=n_viol_late,
            n_viol_fid=n_viol_fid,
            n_viol_budget=n_viol_budget,
            n_viol_expired=n_viol_expired,
            revenue=float(revenue),
            op_cost=float(op_cost),
            prov_cost=float(prov_cost),
            refund=float(refund),
            profit=float(profit),
            client_cost_net_sum=float(client_cost_net_sum),
            latency_norm_sum=float(latency_norm_sum),
            quality_loss_sum=float(quality_loss_sum),
            energy_sum=float(energy_sum),
            busy_slot_ticks=float(busy_slot_ticks),
            prov_slot_ticks=float(prov_slot_ticks),
            sla_pred_sum=float(sla_pred_sum),
            sla_real_sum=float(sla_real_sum),
            brier_terms=brier_terms,
            opt_latency_ticks=float(self._opt_latency_this_tick),
        )

        # Advance tick clock, backend models, and ingest next tick's arrivals
        self._now_tick = next_tick
        self._prov_applied_this_tick = False
        self._prov_cost_this_tick = 0.0
        self._opt_latency_this_tick = 0.0

        if next_tick < self.horizon_ticks:
            for idx, model in enumerate(self._models):
                model.step(next_tick, self.trace, idx)
            new_arrivals = list(self.trace.arrivals.get(next_tick, []))
            self._queue.extend(new_arrivals)
            self._total_arrived += len(new_arrivals)
            self._arrived_this_tick = len(new_arrivals)
            self._arrival_rate_ema = (1.0 - alpha_ema) * self._arrival_rate_ema + alpha_ema * float(len(new_arrivals))
        else:
            self._arrived_this_tick = 0

        return summary

    def observable_state(self) -> ObservableState:
        """Build ObservableState (the ONLY object agents ever receive) (§6.2, §14.5, §14.9)."""
        mask = self.feedback_mask
        outcomes_on = mask is None or mask.outcomes
        telemetry_on = mask is None or mask.telemetry
        monitor_on = mask is None or mask.monitor

        backend_obs = [m.to_backend_obs(self._now_tick, mask) for m in self._models]

        q = self._queue
        q_len = len(q)
        if q_len > 0:
            mean_nq = float(np.mean([j.n_qubits for j in q]))
            slacks = [max(0.0, float(j.deadline_tick - self._now_tick)) for j in q]
            mean_slack = float(np.mean(slacks))
            mean_budget = float(np.mean([j.budget for j in q]))
            mean_fmin = float(np.mean([j.min_fidelity for j in q]))
            mean_prio = float(np.mean([j.priority for j in q]))
            urgent_frac = float(np.mean([1.0 if s < 5.0 else 0.0 for s in slacks]))
            backlog_age = float(np.mean([max(0.0, float(self._now_tick - j.arrival_tick)) for j in q]))
        else:
            mean_nq = 0.0
            mean_slack = 0.0
            mean_budget = 0.0
            mean_fmin = 0.0
            mean_prio = 0.0
            urgent_frac = 0.0
            backlog_age = 0.0

        workload_obs = WorkloadObs(
            queue_len=q_len,
            mean_n_qubits=mean_nq,
            mean_slack=mean_slack,
            mean_budget=mean_budget,
            mean_f_min=mean_fmin,
            mean_priority=mean_prio,
            arrival_rate_ema=float(self._arrival_rate_ema / self._arrival_rate_ref),
            urgent_fraction=urgent_frac,
        )

        price_trend = (
            float(np.mean([b.price_est for b in backend_obs])) - 1.0
            if (monitor_on and backend_obs)
            else 0.0
        )
        context_obs = ContextObs(
            t_frac=float(self._now_tick) / float(max(1, self.horizon_ticks)),
            price_trend=price_trend,
            backlog_age=backlog_age,
            sla_viol_ema=float(self._sla_viol_ema) if outcomes_on else 0.0,
            util_ema=float(self._util_ema) if outcomes_on else 0.0,
            deferral_ema=float(self._deferral_ema) if outcomes_on else 0.0,
        )

        if telemetry_on:
            tel = SolverTelemetry(
                fallback_rate_ema=self._telemetry.fallback_rate_ema,
                p_alloc_feas_ema=self._telemetry.p_alloc_feas_ema,
                opt_latency_ema_ticks=self._telemetry.opt_latency_ema_ticks,
                gap_vs_greedy_ema=self._telemetry.gap_vs_greedy_ema,
                last_route=self._telemetry.last_route,
                last_budget=self._telemetry.last_budget,
            )
        else:
            tel = SolverTelemetry(
                fallback_rate_ema=0.0,
                p_alloc_feas_ema=0.0,
                opt_latency_ema_ticks=0.0,
                gap_vs_greedy_ema=0.0,
                last_route=0,
                last_budget=0,
            )

        return ObservableState(
            backends=backend_obs,
            workload=workload_obs,
            context=context_obs,
            telemetry=tel,
        )


def _fcfs_calibration_run(
    catalog: list[BackendSpec],
    arrival_rate: float,
    seed: int,
    *,
    steady_cfg_path: Path,
    refund_fraction: float = 0.5,
    energy_price: float = 0.10,
) -> dict[str, float]:
    """Run FCFS with FixedProvisioner(level=1) on steady trace and return utilisation, eligibility, revenue, energy."""
    from qrapid.baselines.policies import FixedProvisioner
    from qrapid.baselines.schedulers import schedule_fcfs

    raw_scen = yaml.safe_load(steady_cfg_path.read_text(encoding="utf-8"))
    params = dict(raw_scen.get("params", {}))
    params["arrival_rate_base"] = float(arrival_rate)
    scen_dict = {
        "family": "steady",
        "horizon_ticks": int(raw_scen.get("horizon_ticks", HORIZON_TICKS)),
        "params": params,
        "job_mix": dict(raw_scen.get("job_mix", {})),
        "config_id": f"cal_{seed}_{arrival_rate:.4f}",
    }
    trace = generate_trace("steady", scen_dict, catalog, seed=seed, split="train")
    sim = QaaSSimulator(trace, catalog, refund_fraction=refund_fraction, energy_price=energy_price)
    sim.reset()
    prov = FixedProvisioner(level=1)

    busy_sum = 0.0
    prov_sum = 0.0
    revs: list[float] = []
    energies_tick: list[float] = []
    arrivals_checked = 0
    arrivals_with_eligible = 0

    while not sim.done:
        mask = prov.select(sim.backend_states(), sim.queue())
        sim.apply_provisioning(mask)
        # Check eligibility fraction for new arrivals at current tick
        for job in trace.arrivals.get(sim.now, []):
            arrivals_checked += 1
            if sim.eligible_for_job(job):
                arrivals_with_eligible += 1
        assigns = schedule_fcfs(sim)
        if assigns:
            sim.execute(assigns, dispatch_delay_ticks=0.0)
        summary = sim.advance()
        busy_sum += summary.busy_slot_ticks
        prov_sum += summary.prov_slot_ticks
        revs.append(summary.revenue)
        energies_tick.append(summary.energy_sum)

    job_energies = [
        max(0.0, (r.end_tick - r.start_tick) * float(TICK_SECONDS)) * catalog[r.backend_idx].energy_per_s
        for r in sim.completed_records
    ]
    nonzero_revs = [x for x in revs if x > 0.0]
    nonzero_energies = [x for x in energies_tick if x > 0.0]
    return {
        "utilisation": busy_sum / max(1e-9, prov_sum),
        "eligible_frac": float(arrivals_with_eligible) / float(max(1, arrivals_checked)),
        "median_revenue_per_tick": float(np.median(revs)) if revs else 0.0,
        "median_nonzero_revenue_per_tick": float(np.median(nonzero_revs)) if nonzero_revs else 1.0,
        "mean_revenue_per_tick": float(np.mean(revs)) if revs else 0.0,
        "median_energy_per_tick": float(np.median(energies_tick)) if energies_tick else 0.0,
        "median_nonzero_energy_per_tick": float(np.median(nonzero_energies)) if nonzero_energies else 1.0,
        "median_job_energy": float(np.median(job_energies)) if job_energies else 1.0,
    }


def _update_calibration_json(cal_path: Path, updates: dict[str, Any]) -> None:
    data: dict[str, Any] = {}
    if cal_path.exists():
        data = json.loads(cal_path.read_text(encoding="utf-8"))
    sim_cal = dict(data.get("simulator_calibration", {}))
    sim_cal.update(updates)
    sim_cal["status"] = "calibrated_phase_2"
    data["simulator_calibration"] = sim_cal
    cal_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def calibrate_arrival_rate(
    catalog: list[BackendSpec],
    target_util: float = 0.7,
    seed: int = 0,
    *,
    steady_cfg_path: Path | None = None,
    calibration_path: Path | None = None,
) -> float:
    """Calibrate steady arrival_rate_base so FCFS utilisation is near target_util (§7.3, §14.5)."""
    repo_root = Path(__file__).resolve().parents[3]
    scen_path = steady_cfg_path or (repo_root / "configs" / "scenarios" / "steady.yaml")
    cal_path = calibration_path or (repo_root / "calibration.json")

    lo, hi = 0.2, 5.0
    best_rate = 1.5
    best_stats: dict[str, float] = {}
    best_err = float("inf")

    # Binary search over steady arrival rate (averaged over 3 seeds for stability)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        runs = [
            _fcfs_calibration_run(catalog, mid, seed + k, steady_cfg_path=scen_path)
            for k in range(3)
        ]
        util = float(np.mean([r["utilisation"] for r in runs]))
        elig = float(np.mean([r["eligible_frac"] for r in runs]))
        err = abs(util - target_util)
        if err < best_err:
            best_err = err
            best_rate = mid
            best_stats = {"utilisation": util, "eligible_frac": elig}
        if util < target_util:
            lo = mid
        else:
            hi = mid

    _update_calibration_json(
        cal_path,
        {
            "lambda_base": float(round(best_rate, 4)),
            "steady_fcfs_utilisation": float(best_stats.get("utilisation", 0.0)),
            "steady_eligible_arrival_frac": float(best_stats.get("eligible_frac", 0.0)),
        },
    )
    return float(round(best_rate, 4))


def calibrate_profit_scale(
    catalog: list[BackendSpec],
    arrival_rate: float | None = None,
    seed: int = 0,
    *,
    steady_cfg_path: Path | None = None,
    calibration_path: Path | None = None,
    default_cfg_path: Path | None = None,
) -> float:
    """Calibrate profit scale S_P (median FCFS revenue per tick in steady) and energy/latency scales (§5.5, §14.5)."""
    repo_root = Path(__file__).resolve().parents[3]
    scen_path = steady_cfg_path or (repo_root / "configs" / "scenarios" / "steady.yaml")
    cal_path = calibration_path or (repo_root / "calibration.json")
    def_path = default_cfg_path or (repo_root / "configs" / "default.yaml")

    if arrival_rate is None:
        raw_scen = yaml.safe_load(scen_path.read_text(encoding="utf-8"))
        arrival_rate = float(raw_scen.get("params", {}).get("arrival_rate_base", 1.5))

    runs = [
        _fcfs_calibration_run(catalog, arrival_rate, seed + 100 + k, steady_cfg_path=scen_path)
        for k in range(5)
    ]
    med_all_rev = float(np.median([r["median_revenue_per_tick"] for r in runs]))
    med_nz_rev = float(np.median([r["median_nonzero_revenue_per_tick"] for r in runs]))
    mean_rev = float(np.mean([r["mean_revenue_per_tick"] for r in runs]))
    s_p = med_all_rev if med_all_rev > 0.0 else max(1.0, med_nz_rev)

    med_all_en = float(np.median([r["median_energy_per_tick"] for r in runs]))
    med_nz_en = float(np.median([r["median_nonzero_energy_per_tick"] for r in runs]))
    e_scale = med_all_en if med_all_en > 0.0 else max(1.0, med_nz_en)
    e_ref = max(1.0, float(np.median([r["median_job_energy"] for r in runs])))

    def_raw = yaml.safe_load(def_path.read_text(encoding="utf-8"))
    timing = def_raw["opt_device_timing"]
    t_eval = float(timing["shots_per_eval"]) * float(timing["t_shot_s"]) + float(timing["t_overhead_s"])
    max_evals_2 = int(def_raw["budgets"][2]["max_evals"])
    t_ref = (max_evals_2 * t_eval) / float(TICK_SECONDS)

    _update_calibration_json(
        cal_path,
        {
            "profit_scale_S_P": s_p,
            "profit_scale_method": "median_all_ticks" if med_all_rev > 0.0 else "median_nonzero_completion_ticks",
            "mean_revenue_per_tick": mean_rev,
            "E_scale": e_scale,
            "E_ref": e_ref,
            "T_ref": t_ref,
        },
    )
    return s_p
