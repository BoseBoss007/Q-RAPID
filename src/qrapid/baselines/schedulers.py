"""Classical scheduling baselines (FCFS, Round Robin, Best Fit, Min-Min) (§10.1, §14.11)."""

from __future__ import annotations

from typing import Any

import numpy as np

from qrapid.baselines.policies import FixedProvisioner
from qrapid.core.config import Config
from qrapid.core.types import BackendSpec, Job, OptionEstimate
from qrapid.envs.qaas_sim import QaaSSimulator, TickSummary
from qrapid.envs.traces import ScenarioTrace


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


def run_scheduler_baseline(
    name: str,
    trace: ScenarioTrace,
    cfg: Config,
    rng: np.random.Generator,
    *,
    catalog: list[BackendSpec] | None = None,
) -> dict[str, Any]:
    """Run a Phase 2 scheduling baseline on ScenarioTrace with FixedProvisioner(level=1) (§10.1, §14.11).

    Phase 4 solver-backed baselines (greedy_window, cpsat_window, cpsat_full_queue) are deferred to Phase 4.
    """
    _ = rng  # exogenous and execution noise derive from trace for paired comparison
    if name in ("greedy_window", "cpsat_window", "cpsat_full_queue"):
        raise NotImplementedError(f"Baseline {name!r} requires Phase 4 solvers.")
    if name not in ("fcfs", "round_robin", "best_fit", "min_min"):
        raise ValueError(f"Unknown scheduler baseline: {name!r}")

    if catalog is None:
        from pathlib import Path
        from qrapid.envs.backends import load_catalog

        catalog = load_catalog(Path(__file__).resolve().parents[3] / "configs" / "backends" / "catalog_default.yaml")

    sim = QaaSSimulator(
        trace,
        catalog,
        refund_fraction=cfg.refund_fraction,
        energy_price=cfg.energy_price,
        chance=cfg.chance,
    )
    sim.reset()
    provisioner = FixedProvisioner(level=1)
    rr_cursor = 0
    summaries: list[TickSummary] = []

    while not sim.done:
        mask = provisioner.select(sim.backend_states(), sim.queue())
        sim.apply_provisioning(mask)

        if name == "fcfs":
            assigns = schedule_fcfs(sim)
        elif name == "round_robin":
            assigns, rr_cursor = schedule_round_robin(sim, rr_cursor)
        elif name == "best_fit":
            assigns = schedule_best_fit(sim)
        else:
            assigns = schedule_min_min(sim)

        if assigns:
            sim.execute(assigns, dispatch_delay_ticks=0.0)
        summaries.append(sim.advance())

    busy_sum = sum(s.busy_slot_ticks for s in summaries)
    prov_sum = sum(s.prov_slot_ticks for s in summaries)
    n_completed = sum(s.n_completed for s in summaries)
    n_expired = sum(s.n_expired for s in summaries)
    sla_real = sum(s.sla_real_sum for s in summaries)
    n_resolved = n_completed + n_expired

    return {
        "scheduler": name,
        "tick_summaries": summaries,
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
    }
