"""Windowed AllocationInstance builder with slack-aware qubit cap checking (§5.1, §14.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from qrapid.allocation.costs import raw_cost_matrix, resolve_e_ref
from qrapid.allocation.eligibility import eligible_options_with_stats
from qrapid.allocation.feasibility import plan_capacity_encoding, qubit_count, validate_global_budget
from qrapid.core.config import ObjectiveWeights
from qrapid.core.constants import MAX_ELIGIBLE_PER_JOB
from qrapid.core.errors import ContractError
from qrapid.core.types import AllocationInstance, BackendState, ChanceConfig, FeedbackMask, Job, OptionEstimate

QueuePolicy = Literal["fcfs", "edf", "priority_edf"]
_MAX_WINDOW_JOBS = 4


def _order_queue(queue: list[Job], policy: QueuePolicy) -> list[Job]:
    if policy == "fcfs":
        return sorted(queue, key=lambda j: (j.arrival_tick, j.job_id))
    if policy == "edf":
        return sorted(queue, key=lambda j: (j.deadline_tick, j.arrival_tick, j.job_id))
    if policy == "priority_edf":
        return sorted(queue, key=lambda j: (-j.priority, j.deadline_tick, j.arrival_tick, j.job_id))
    raise ContractError(f"Unknown queue ordering policy: {policy!r}")


def build_instance(
    queue: list[Job],
    backends: list[BackendState],
    now: int,
    weights: ObjectiveWeights,
    policy: QueuePolicy,
    qubit_cap: int,
    *,
    allow_defer: bool = True,
    opt_latency_s: float = 0.0,
    chance: ChanceConfig = ChanceConfig(),
    max_eligible: int = MAX_ELIGIBLE_PER_JOB,
    global_budget: float | None = None,
    e_ref: float | None = None,
    calibration_path: Path | str | None = None,
    feedback_mask: FeedbackMask | None = None,
    energy_price: float = 0.10,
    capacity_mode: Literal["auto", "pairwise", "slack"] = "auto",
    max_window: int = _MAX_WINDOW_JOBS,
) -> tuple[AllocationInstance | None, list[Job]]:
    """Build a qubit-capped AllocationInstance over candidate backends, preserving outside jobs (§14.3)."""
    if qubit_cap < 0:
        raise ContractError(f"qubit_cap must be non-negative, got {qubit_cap}")
    if max_window < 1:
        raise ContractError(f"max_window must be >= 1, got {max_window}")
    g_budget = validate_global_budget(global_budget)

    ordered = _order_queue(queue, policy)
    if not ordered:
        return None, []

    e_ref_val = resolve_e_ref({"E_ref": e_ref, "calibration_path": calibration_path})

    local_global_idx = [idx for idx, st in enumerate(backends) if st.provisioned and st.available]
    if not local_global_idx:
        return None, list(queue)

    capacity = np.array(
        [sum(1 for t in backends[idx].slot_free_at if t <= float(now)) for idx in local_global_idx],
        dtype=np.int64,
    )

    selected_jobs: list[Job] = []
    selected_opts: list[list[OptionEstimate]] = []
    outside_jobs: list[Job] = []
    skipped_for_cap = 0
    pruned_options_total = 0

    for job in ordered:
        if len(selected_jobs) >= max_window:
            outside_jobs.append(job)
            continue

        opts, n_pruned = eligible_options_with_stats(
            job,
            backends,
            now,
            opt_latency_s,
            weights,
            chance,
            e_ref=e_ref_val,
            calibration_path=calibration_path,
            feedback_mask=feedback_mask,
            energy_price=energy_price,
            max_eligible=max_eligible,
        )
        if not opts:
            # Jobs with no eligible option remain outside/queued (§14.3)
            outside_jobs.append(job)
            continue

        tent_jobs = [*selected_jobs, job]
        tent_opts = [*selected_opts, opts]
        tent_demand = np.ones(len(tent_jobs), dtype=np.int64)
        q_needed = qubit_count(
            tent_opts,
            capacity,
            tent_demand,
            allow_defer,
            backend_idx=local_global_idx,
            capacity_mode=capacity_mode,
        )
        if q_needed <= qubit_cap:
            selected_jobs.append(job)
            selected_opts.append(opts)
            pruned_options_total += n_pruned
        else:
            skipped_for_cap += 1
            outside_jobs.append(job)

    if not selected_jobs:
        return None, list(queue)

    demand = np.ones(len(selected_jobs), dtype=np.int64)
    enc_map = plan_capacity_encoding(
        selected_opts,
        capacity,
        demand,
        backend_idx=local_global_idx,
        capacity_mode=capacity_mode,
    )
    final_q = qubit_count(
        selected_opts,
        capacity,
        demand,
        allow_defer,
        backend_idx=local_global_idx,
        capacity_mode=capacity_mode,
    )
    raw_cost, defer_cost = raw_cost_matrix(
        selected_opts,
        weights,
        now,
        {"jobs": selected_jobs, "backends": backends, "E_ref": e_ref_val},
    )

    inst = AllocationInstance(
        jobs=selected_jobs,
        backend_idx=local_global_idx,
        options=selected_opts,
        raw_cost=raw_cost,
        defer_cost=defer_cost,
        capacity=capacity,
        demand=demand,
        global_budget=g_budget,
        now_tick=int(now),
        allow_defer=bool(allow_defer),
        meta={
            "policy": policy,
            "qubit_cap": int(qubit_cap),
            "qubit_count": int(final_q),
            "skipped_for_cap": int(skipped_for_cap),
            "pruned_options": int(pruned_options_total),
            "e_ref": float(e_ref_val),
            "capacity_mode_by_backend": dict(enc_map),
        },
    )
    return inst, outside_jobs
