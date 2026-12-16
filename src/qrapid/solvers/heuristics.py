"""Classical heuristic solvers and exact n<=14 brute-force oracle (§10.2, ADR-0003)."""

from __future__ import annotations

from typing import Literal

import numpy as np

from qrapid.core.constants import QUBIT_CAP_HARD
from qrapid.core.errors import ContractError, InfeasibleInstance, QubitBudgetExceeded
from qrapid.core.types import DEFER, Allocation, AllocationInstance
from qrapid.quantum.qubo import QuboProblem, bits_matrix
from qrapid.solvers._common import (
    compute_allocation_objective,
    make_checked_allocation,
    validate_allocation_instance,
    validate_int_scalar,
)


def _job_order_indices(inst: AllocationInstance, order: Literal["fcfs", "edf", "priority"]) -> list[int]:
    n = len(inst.jobs)
    if order == "fcfs":
        return sorted(range(n), key=lambda i: (inst.jobs[i].arrival_tick, inst.jobs[i].job_id, i))
    if order == "edf":
        return sorted(
            range(n),
            key=lambda i: (inst.jobs[i].deadline_tick, inst.jobs[i].arrival_tick, inst.jobs[i].job_id, i),
        )
    if order == "priority":
        return sorted(
            range(n),
            key=lambda i: (
                -inst.jobs[i].priority,
                inst.jobs[i].deadline_tick,
                inst.jobs[i].arrival_tick,
                inst.jobs[i].job_id,
                i,
            ),
        )
    raise ContractError(f"Unknown greedy order: {order!r}")


def greedy(inst: AllocationInstance, order: Literal["fcfs", "edf", "priority"] = "fcfs") -> Allocation:
    """Greedy capacity- and budget-aware allocator; compares min option cost vs defer_cost (§10.2, ADR-0003).

    Deterministic tie-breaking:
      - Among equal-raw_cost feasible options: lowest option index wins.
      - Between min feasible option cost and defer_cost[i]: DEFER is chosen strictly when
        defer_cost[i] < best_opt_cost; exact equality executes the cheapest feasible option.
    """
    cap_arr, dem_arr, g_budget, g_to_l = validate_allocation_instance(inst)
    job_order = _job_order_indices(inst, order)

    rem_cap = cap_arr.copy()
    rem_budget: float | None = float(g_budget) if g_budget is not None else None
    assign = [DEFER] * len(inst.jobs)

    for i in job_order:
        q_i = int(dem_arr[i])
        best_opt: int | None = None
        best_cost = float("inf")

        for o_idx, opt in enumerate(inst.options[i]):
            local_j = g_to_l[int(opt.backend_idx)]
            if int(rem_cap[local_j]) < q_i:
                continue
            c_client = float(opt.client_cost)
            if rem_budget is not None and c_client > rem_budget + 1e-12:
                continue
            raw_c = float(inst.raw_cost[i][o_idx])
            if raw_c < best_cost:
                best_cost = raw_c
                best_opt = o_idx

        if best_opt is not None:
            if inst.allow_defer and float(inst.defer_cost[i]) < best_cost:
                assign[i] = DEFER
            else:
                assign[i] = best_opt
                chosen_opt = inst.options[i][best_opt]
                rem_cap[g_to_l[int(chosen_opt.backend_idx)]] -= q_i
                if rem_budget is not None:
                    rem_budget = max(0.0, rem_budget - float(chosen_opt.client_cost))
        elif inst.allow_defer:
            assign[i] = DEFER
        elif len(inst.options[i]) > 0:
            # All feasible options exhausted under allow_defer=False -> assign cheapest nominal option (marks infeasible)
            fallback_opt = min(range(len(inst.options[i])), key=lambda o: (float(inst.raw_cost[i][o]), o))
            assign[i] = fallback_opt
            chosen_opt = inst.options[i][fallback_opt]
            rem_cap[g_to_l[int(chosen_opt.backend_idx)]] -= q_i
            if rem_budget is not None:
                rem_budget -= float(chosen_opt.client_cost)
        else:
            assign[i] = DEFER

    return make_checked_allocation(inst, assign)


def _validate_rng(rng: np.random.Generator) -> np.random.Generator:
    if not isinstance(rng, np.random.Generator):
        raise ContractError(f"Expected np.random.Generator, got {type(rng)!r}")
    return rng


def local_search(
    inst: AllocationInstance,
    start: Allocation | None,
    rng: np.random.Generator,
    max_iters: int = 200,
) -> Allocation:
    """Best-improvement feasible hill climb over 1-job re-assignments and 2-job exchanges (§10.2)."""
    validate_allocation_instance(inst)
    _validate_rng(rng)
    iters_i = validate_int_scalar(max_iters, name="max_iters", min_value=0)

    if start is None:
        current = greedy(inst)
    else:
        if not isinstance(start, Allocation):
            raise ContractError(f"Expected Allocation or None for start, got {type(start)!r}")
        current = make_checked_allocation(inst, start.assign)

    n_jobs = len(inst.jobs)
    choices_per_job: list[list[int]] = [
        list(range(len(inst.options[i]))) + ([DEFER] if inst.allow_defer else [])
        for i in range(n_jobs)
    ]

    # Precompute candidate backend sharing to keep pair moves fast for N <= 16 while exhaustive for N <= 8
    backends_by_job: list[set[int]] = [
        {int(o.backend_idx) for o in inst.options[i]} for i in range(n_jobs)
    ]

    for _ in range(iters_i):
        best_assigns: list[list[int]] = []
        best_obj = current.objective
        best_feasible = current.feasible

        def consider(cand_assign: list[int]) -> None:
            nonlocal best_assigns, best_obj, best_feasible
            cand = make_checked_allocation(inst, cand_assign)
            if not cand.feasible:
                return
            if (not best_feasible) or (cand.objective < best_obj - 1e-12):
                best_feasible = True
                best_obj = cand.objective
                best_assigns = [cand.assign]
            elif abs(cand.objective - best_obj) <= 1e-12 and cand.assign != current.assign:
                # Only record an equal-cost move if it improved over current
                if (not current.feasible) or (cand.objective < current.objective - 1e-12):
                    best_assigns.append(cand.assign)

        # 1. Single-job moves
        for i in range(n_jobs):
            cur_choice = current.assign[i]
            for c_new in choices_per_job[i]:
                if c_new == cur_choice:
                    continue
                cand_assign = list(current.assign)
                cand_assign[i] = c_new
                consider(cand_assign)

        # 2. Pair swaps / two-job simultaneous re-assignments
        for i1 in range(n_jobs):
            c1_cur = current.assign[i1]
            for i2 in range(i1 + 1, n_jobs):
                if n_jobs > 8 and inst.global_budget is None and not (backends_by_job[i1] & backends_by_job[i2]):
                    continue
                c2_cur = current.assign[i2]
                for c1_new in choices_per_job[i1]:
                    if c1_new == c1_cur:
                        continue
                    for c2_new in choices_per_job[i2]:
                        if c2_new == c2_cur:
                            continue
                        cand_assign = list(current.assign)
                        cand_assign[i1] = c1_new
                        cand_assign[i2] = c2_new
                        consider(cand_assign)

        if not best_assigns:
            break
        chosen_idx = 0 if len(best_assigns) == 1 else int(rng.integers(0, len(best_assigns)))
        current = make_checked_allocation(inst, best_assigns[chosen_idx])

    return current


def random_sampling(inst: AllocationInstance, n_samples: int, rng: np.random.Generator) -> Allocation:
    """Draw uniformly random per-job assignments; keep lowest-objective feasible; DEFER-all if none (§10.2)."""
    validate_allocation_instance(inst)
    _validate_rng(rng)
    n_samp = validate_int_scalar(n_samples, name="n_samples", min_value=0)

    n_jobs = len(inst.jobs)
    choices_per_job: list[list[int]] = [
        list(range(len(inst.options[i]))) + ([DEFER] if inst.allow_defer else [])
        for i in range(n_jobs)
    ]

    if n_samp > 0 and any(len(c) == 0 for c in choices_per_job):
        return make_checked_allocation(inst, [c[0] if c else DEFER for c in choices_per_job])

    best_feasible: Allocation | None = None
    last_sample: Allocation | None = None

    for _ in range(n_samp):
        assign = [choices_per_job[i][int(rng.integers(0, len(choices_per_job[i])))] for i in range(n_jobs)]
        cand = make_checked_allocation(inst, assign)
        last_sample = cand
        if cand.feasible and (best_feasible is None or cand.objective < best_feasible.objective - 1e-12):
            best_feasible = cand

    if best_feasible is not None:
        return best_feasible
    if inst.allow_defer:
        return make_checked_allocation(inst, [DEFER] * n_jobs)
    if last_sample is not None:
        return last_sample
    return make_checked_allocation(inst, [choices_per_job[i][0] if choices_per_job[i] else DEFER for i in range(n_jobs)])


def brute_force(qp: QuboProblem) -> tuple[Allocation, float]:
    """Exhaustive exact evaluation over qp.objective_vector(); restricted to n <= QUBIT_CAP_HARD (14) (§10.2)."""
    if not isinstance(qp, QuboProblem):
        raise ContractError(f"Expected QuboProblem, got {type(qp)!r}")
    if qp.n > QUBIT_CAP_HARD:
        raise QubitBudgetExceeded(qp.n, QUBIT_CAP_HARD)

    obj_vec = qp.objective_vector()
    if np.all(np.isinf(obj_vec)):
        raise InfeasibleInstance("QuboProblem has no feasible allocation")

    best_idx = int(np.argmin(obj_vec))
    best_bits = bits_matrix(qp.n)[best_idx]
    alloc = qp.decode(best_bits)
    best_val = float(obj_vec[best_idx])
    if not alloc.feasible:
        raise ContractError("Internal error: brute_force selected an infeasible basis state")
    _ = compute_allocation_objective(qp.instance, alloc.assign)
    return alloc, best_val
