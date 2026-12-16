"""Classical scheduling baselines and S1 classical orchestration runner (§10.1, §10.4, §14.11, ADR-0003)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from qrapid.allocation.model import build_instance
from qrapid.baselines.policies import FixedProvisioner, HeuristicOrchestrator
from qrapid.core.config import Config, ObjectiveWeights, config_hash
from qrapid.core.constants import JOBS_Q_MAX, MAX_ELIGIBLE_PER_JOB
from qrapid.core.manifest import get_git_hash
from qrapid.core.seeding import derive_seed, make_rng
from qrapid.core.types import (
    DEFER,
    BackendSpec,
    ChanceConfig,
    Job,
    OptionEstimate,
    RoundSolution,
    SolverTelemetry,
    SystemSpec,
)
from qrapid.envs.qaas_sim import QaaSSimulator, TickSummary
from qrapid.envs.traces import ScenarioTrace
from qrapid.metrics.collectors import EpisodeMetrics, summarize_episode
from qrapid.solvers._common import make_checked_allocation
from qrapid.solvers.cpsat import solve_cpsat
from qrapid.solvers.fallback import FallbackReason, _default_telemetry, _update_telemetry, solve_round
from qrapid.solvers.heuristics import greedy

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def load_objective_preset(
    preset_name: str,
    *,
    repo_root: Path | None = None,
) -> tuple[ObjectiveWeights, float]:
    """Load ObjectiveWeights and tau_fid from configs/objective_presets.yaml (§7.5)."""
    root = repo_root or _DEFAULT_REPO_ROOT
    presets_raw = yaml.safe_load((root / "configs" / "objective_presets.yaml").read_text(encoding="utf-8"))["presets"]
    if preset_name not in presets_raw:
        raise ValueError(f"Unknown objective preset {preset_name!r}; available={sorted(presets_raw.keys())}")
    entry = dict(presets_raw[preset_name])
    tau_fid = float(entry.pop("tau_fid"))
    weights = ObjectiveWeights.model_validate(entry)
    return weights, tau_fid


def _free_slots_map(sim: QaaSSimulator) -> dict[int, int]:
    """Return available concurrent slots at current tick per backend (<= spec.slots)."""
    now = float(sim.now)
    out: dict[int, int] = {}
    for idx, state in enumerate(sim.backend_states()):
        if not state.provisioned or not state.available:
            out[idx] = 0
        else:
            out[idx] = sum(1 for t in state.slot_free_at if t <= now)
    return out


def _eligible_with_capacity(
    sim: QaaSSimulator,
    job: Job,
    rem_slots: dict[int, int],
) -> list[OptionEstimate]:
    opts = sim.eligible_for_job(job)
    return [o for o in opts if rem_slots.get(o.backend_idx, 0) > 0]


def schedule_fcfs(sim: QaaSSimulator) -> list[tuple[Job, int]]:
    """FCFS: jobs in arrival order; each to eligible backend with earliest estimated completion (§10.1)."""
    rem_slots = _free_slots_map(sim)
    jobs = sorted(sim.queue(), key=lambda j: (j.arrival_tick, j.job_id))
    assignments: list[tuple[Job, int]] = []
    for job in jobs:
        opts = _eligible_with_capacity(sim, job, rem_slots)
        if not opts:
            continue
        best = min(opts, key=lambda o: (o.completion_tick, o.client_cost, o.backend_idx))
        assignments.append((job, best.backend_idx))
        rem_slots[best.backend_idx] -= 1
    return assignments


def schedule_round_robin(sim: QaaSSimulator, cursor: int = 0) -> tuple[list[tuple[Job, int]], int]:
    """Round Robin: cycle through eligible backends in catalogue order (§10.1)."""
    rem_slots = _free_slots_map(sim)
    n_backends = len(sim.backend_states())
    jobs = sorted(sim.queue(), key=lambda j: (j.arrival_tick, j.job_id))
    assignments: list[tuple[Job, int]] = []
    if n_backends == 0:
        return assignments, cursor

    cur = cursor % n_backends
    for job in jobs:
        opts_by_b = {o.backend_idx: o for o in _eligible_with_capacity(sim, job, rem_slots)}
        if not opts_by_b:
            continue
        chosen: int | None = None
        for offset in range(n_backends):
            b_idx = (cur + offset) % n_backends
            if b_idx in opts_by_b:
                chosen = b_idx
                break
        if chosen is not None:
            assignments.append((job, chosen))
            rem_slots[chosen] -= 1
            cur = (chosen + 1) % n_backends
    return assignments, cur


def schedule_best_fit(sim: QaaSSimulator) -> list[tuple[Job, int]]:
    """Best Fit: eligible backend with smallest remaining free-slot count >= 0 after assignment, ties -> lowest cost (§10.1)."""
    rem_slots = _free_slots_map(sim)
    jobs = sorted(sim.queue(), key=lambda j: (j.arrival_tick, j.job_id))
    assignments: list[tuple[Job, int]] = []
    for job in jobs:
        opts = _eligible_with_capacity(sim, job, rem_slots)
        if not opts:
            continue
        best = min(
            opts,
            key=lambda o: (rem_slots[o.backend_idx] - 1, o.client_cost, o.backend_idx),
        )
        assignments.append((job, best.backend_idx))
        rem_slots[best.backend_idx] -= 1
    return assignments


def schedule_min_min(sim: QaaSSimulator) -> list[tuple[Job, int]]:
    """Min-Min: repeatedly pick (job, backend) with smallest estimated completion time (§10.1)."""
    rem_slots = _free_slots_map(sim)
    remaining = list(sim.queue())
    assignments: list[tuple[Job, int]] = []
    while remaining:
        best_pair: tuple[Job, OptionEstimate] | None = None
        best_key: tuple[float, float, int, int] | None = None
        for job in remaining:
            opts = _eligible_with_capacity(sim, job, rem_slots)
            for opt in opts:
                key = (opt.completion_tick, opt.client_cost, job.job_id, opt.backend_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (job, opt)
        if best_pair is None:
            break
        job_chosen, opt_chosen = best_pair
        assignments.append((job_chosen, opt_chosen.backend_idx))
        rem_slots[opt_chosen.backend_idx] -= 1
        remaining = [j for j in remaining if j.job_id != job_chosen.job_id]
    return assignments


def _dispatch_pairs_from_allocation(inst: Any, assign: list[int]) -> list[tuple[Job, int]]:
    pairs: list[tuple[Job, int]] = []
    for i, opt_idx in enumerate(assign):
        if opt_idx != DEFER:
            pairs.append((inst.jobs[i], int(inst.options[i][opt_idx].backend_idx)))
    return pairs


def _resolve_catalog(catalog: list[BackendSpec] | None) -> list[BackendSpec]:
    if catalog is not None:
        return catalog
    from qrapid.envs.backends import load_catalog

    return load_catalog(_DEFAULT_REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")


def run_scheduler_trace(
    name: str,
    trace: ScenarioTrace,
    cfg: Config,
    rng: np.random.Generator,
    *,
    catalog: list[BackendSpec] | None = None,
    preset: str = "balanced",
    calibration_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run any classical scheduling baseline and return raw tick-level accounting traces (D-1)."""
    valid_names = (
        "fcfs",
        "round_robin",
        "best_fit",
        "min_min",
        "greedy_window",
        "cpsat_window",
        "cpsat_full_queue",
    )
    if name not in valid_names:
        raise ValueError(f"Unknown scheduler baseline: {name!r}")

    t_ep0 = time.perf_counter()
    cat = _resolve_catalog(catalog)
    weights, tau_fid = load_objective_preset(preset)
    chance_cfg = ChanceConfig(
        enabled=cfg.chance.enabled,
        tau_late=cfg.chance.tau_late,
        tau_fid=tau_fid,
        tau_budget=cfg.chance.tau_budget,
    )

    sim = QaaSSimulator(
        trace,
        cat,
        refund_fraction=cfg.refund_fraction,
        energy_price=cfg.energy_price,
        chance=chance_cfg,
    )
    sim.reset()
    provisioner = FixedProvisioner(level=1)
    rr_cursor = 0
    summaries: list[TickSummary] = []
    round_solutions: list[RoundSolution] = []
    telemetry = _default_telemetry()

    while not sim.done:
        mask = provisioner.select(sim.backend_states(), sim.queue())
        sim.apply_provisioning(mask)

        assigns: list[tuple[Job, int]] = []
        if name == "fcfs":
            assigns = schedule_fcfs(sim)
        elif name == "round_robin":
            assigns, rr_cursor = schedule_round_robin(sim, rr_cursor)
        elif name == "best_fit":
            assigns = schedule_best_fit(sim)
        elif name == "min_min":
            assigns = schedule_min_min(sim)
        else:
            t_r0 = time.perf_counter()
            max_win = JOBS_Q_MAX if name == "cpsat_full_queue" else 4
            q_cap = sys.maxsize if name == "cpsat_full_queue" else int(cfg.qubit_cap_hard)
            t_inst0 = time.perf_counter()
            inst, _ = build_instance(
                sim.queue(),
                sim.backend_states(),
                sim.now,
                weights,
                "fcfs",
                qubit_cap=q_cap,
                allow_defer=True,
                chance=chance_cfg,
                max_eligible=MAX_ELIGIBLE_PER_JOB,
                calibration_path=calibration_path,
                energy_price=cfg.energy_price,
                capacity_mode=cfg.penalties.capacity_mode,
                max_window=max_win,
            )
            t_inst = float(time.perf_counter() - t_inst0)
            if inst is not None:
                greedy_sol = greedy(inst, order="fcfs")
                if name == "greedy_window":
                    alloc = greedy_sol
                    solver_used = "greedy"
                    fb_reason = FallbackReason.NONE.value
                    cpsat_wall = 0.0
                else:
                    time_lim = (
                        min(2.0, max(float(cfg.cpsat_time_limit_s), 2.0))
                        if name == "cpsat_full_queue"
                        else float(cfg.cpsat_time_limit_s)
                    )
                    cp_seed = derive_seed(int(trace.seed), name, sim.now)
                    res = solve_cpsat(inst, time_limit_s=time_lim, num_workers=1, seed=cp_seed)
                    cpsat_wall = float(res.wall_time_s)
                    if res.status in ("OPTIMAL", "FEASIBLE") and res.allocation is not None and res.allocation.feasible:
                        alloc = res.allocation
                        solver_used = "cpsat"
                        fb_reason = FallbackReason.PPO_CLASSICAL_ONLY.value
                    elif greedy_sol.feasible:
                        alloc = greedy_sol
                        solver_used = "greedy"
                        fb_reason = FallbackReason.CPSAT_FAILED_GREEDY.value
                    else:
                        alloc = make_checked_allocation(inst, [DEFER] * len(inst.jobs))
                        solver_used = "defer_all"
                        fb_reason = FallbackReason.CPSAT_FAILED_GREEDY.value

                round_total = float(time.perf_counter() - t_r0)
                telemetry = _update_telemetry(
                    telemetry,
                    fallback_reason=fb_reason,
                    route_int=0,
                    budget_level=1,
                    modelled_latency_s=cpsat_wall,
                    sol_obj=alloc.objective,
                    greedy_obj=greedy_sol.objective,
                    c_scale=max(1.0, float(len(inst.jobs))),
                    p_alloc_feas=None,
                )
                round_solutions.append(
                    RoundSolution(
                        allocation=alloc,
                        solver_used=solver_used,  # type: ignore[arg-type]
                        solver_mode="real",
                        fallback_reason=fb_reason,
                        n_qubits=0,
                        budget_level=1,
                        n_circuit_evals=0,
                        n_1q=0,
                        n_2q=0,
                        depth=0,
                        p_alloc_feas=None,
                        p_qubo_consistent=None,
                        quantum_candidate_feasible=None,
                        quantum_candidate_objective=None,
                        greedy_objective=float(greedy_sol.objective),
                        oracle_objective=None,
                        modelled_latency_s=cpsat_wall,
                        laptop_wall_s={
                            "instance": t_inst,
                            "qubo": 0.0,
                            "design": 0.0,
                            "vqe": 0.0,
                            "decode": 0.0,
                            "cpsat": cpsat_wall,
                            "total": round_total,
                        },
                        telemetry=telemetry,
                    )
                )
                assigns = _dispatch_pairs_from_allocation(inst, alloc.assign)

        if assigns:
            # Classical scheduling & CP-SAT CPU latency is negligible vs 60s ticks (§7.6) -> deterministic 0.0
            sim.execute(assigns, dispatch_delay_ticks=0.0)
        summaries.append(sim.advance())

    wall_total = float(time.perf_counter() - t_ep0)
    busy_sum = sum(s.busy_slot_ticks for s in summaries)
    prov_sum = sum(s.prov_slot_ticks for s in summaries)
    n_completed = sum(s.n_completed for s in summaries)
    n_expired = sum(s.n_expired for s in summaries)
    sla_real = sum(s.sla_real_sum for s in summaries)
    n_resolved = n_completed + n_expired
    _ = rng

    return {
        "scheduler": name,
        "tick_summaries": summaries,
        "round_solutions": round_solutions,
        "n_arrived": sim.total_arrived,
        "n_completed": n_completed,
        "n_expired": n_expired,
        "n_queued_end": len(sim.queue()),
        "n_executing_end": sim.executing_count,
        "utilisation": busy_sum / max(1e-9, prov_sum),
        "sla_real_rate": sla_real / float(max(1, n_resolved)),
        "profit": sum(s.profit for s in summaries),
        "revenue": sum(s.revenue for s in summaries),
        "op_cost": sum(s.op_cost for s in summaries),
        "prov_cost": sum(s.prov_cost for s in summaries),
        "refund": sum(s.refund for s in summaries),
        "laptop_wall_total_s": wall_total,
    }


def run_scheduler_baseline(
    name: str,
    trace: ScenarioTrace,
    cfg: Config,
    rng: np.random.Generator,
    *,
    catalog: list[BackendSpec] | None = None,
    calibration_path: Path | str | None = None,
) -> EpisodeMetrics:
    """Run a classical scheduling baseline on ScenarioTrace and return EpisodeMetrics (§10.1, §14.11, D-1)."""
    raw = run_scheduler_trace(
        name,
        trace,
        cfg,
        rng,
        catalog=catalog,
        calibration_path=calibration_path,
    )
    return summarize_episode(
        raw["tick_summaries"],
        cfg.reward,
        n_arrived_total=int(raw["n_arrived"]),
        round_solutions=raw["round_solutions"],
        laptop_wall_total_s=float(raw["laptop_wall_total_s"]),
        calibration_path=calibration_path,
        system=name,
        split=trace.split,
        config_id=trace.config_id,
        seed=trace.seed,
        train_seed=None,
        solver_mode="real",
        observation_mode="shot_estimated",
        privileged_reward=0,
        git_hash=get_git_hash(_DEFAULT_REPO_ROOT),
        config_hash=config_hash(cfg),
    )


def run_classical_s1_episode(
    trace: ScenarioTrace,
    cfg: Config,
    rng: np.random.Generator,
    *,
    catalog: list[BackendSpec] | None = None,
    calibration_path: Path | str | None = None,
    benchmark_oracle: bool = False,
) -> EpisodeMetrics:
    """Execute System S1 (HeuristicOrchestrator + classical CP-SAT via solve_round) over a trace (§10.4)."""
    t_ep0 = time.perf_counter()
    cat = _resolve_catalog(catalog)
    spec = SystemSpec(
        name="S1",
        orchestrator="heuristic",
        route_forced="classical",
        budget_level_fixed=1,
        feedback=True,
    )
    orchestrator = HeuristicOrchestrator(
        spec,
        prov_level=1,
        preset="balanced",
        policy="edf",
        budget_level=1,
        route="classical",
    )

    sim = QaaSSimulator(
        trace,
        cat,
        refund_fraction=cfg.refund_fraction,
        energy_price=cfg.energy_price,
        chance=cfg.chance,
    )
    sim.reset()
    telemetry: SolverTelemetry | None = None
    summaries: list[TickSummary] = []
    round_solutions: list[RoundSolution] = []
    ep_rng = make_rng(derive_seed(int(trace.seed), "S1", int(rng.integers(0, 2**31 - 1))))

    while not sim.done:
        obs = sim.observable_state()
        _, preset_name, policy_name, budget_lvl, route_str = orchestrator.decide(obs)
        weights, tau_fid = load_objective_preset(preset_name)
        chance_cfg = ChanceConfig(
            enabled=cfg.chance.enabled,
            tau_late=cfg.chance.tau_late,
            tau_fid=tau_fid,
            tau_budget=cfg.chance.tau_budget,
        )

        mask = orchestrator.select_provisioning(sim.backend_states(), sim.queue())
        sim.apply_provisioning(mask)

        inst, _ = build_instance(
            sim.queue(),
            sim.backend_states(),
            sim.now,
            weights,
            policy_name,  # type: ignore[arg-type]
            qubit_cap=int(cfg.qubit_cap_hard),
            allow_defer=True,
            chance=chance_cfg,
            max_eligible=MAX_ELIGIBLE_PER_JOB,
            calibration_path=calibration_path,
            energy_price=cfg.energy_price,
            capacity_mode=cfg.penalties.capacity_mode,
        )
        if inst is not None:
            round_rng = make_rng(derive_seed(int(trace.seed), "S1_round", sim.now, int(ep_rng.integers(0, 2**31))))
            sol = solve_round(
                inst,
                route_str,  # type: ignore[arg-type]
                budget_lvl,
                cfg,
                controller=None,
                rng=round_rng,
                benchmark_oracle=benchmark_oracle,
                mode="real",
                prev_telemetry=telemetry,
            )
            telemetry = sol.telemetry
            sim.update_telemetry(telemetry)
            round_solutions.append(sol)
            assigns = _dispatch_pairs_from_allocation(inst, sol.allocation.assign)
            if assigns:
                sim.execute(assigns, dispatch_delay_ticks=0.0)

        summaries.append(sim.advance())

    wall_total = float(time.perf_counter() - t_ep0)
    return summarize_episode(
        summaries,
        cfg.reward,
        n_arrived_total=sim.total_arrived,
        round_solutions=round_solutions,
        laptop_wall_total_s=wall_total,
        calibration_path=calibration_path,
        system="S1",
        split=trace.split,
        config_id=trace.config_id,
        seed=trace.seed,
        train_seed=None,
        solver_mode="real",
        observation_mode="shot_estimated",
        privileged_reward=0,
        git_hash=get_git_hash(_DEFAULT_REPO_ROOT),
        config_hash=config_hash(cfg),
    )
