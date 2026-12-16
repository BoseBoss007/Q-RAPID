"""Shared validation and evaluation helpers for Phase 4 classical solvers."""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

from qrapid.allocation.feasibility import (
    _resolve_local_index_map,
    check_allocation,
    validate_global_budget,
    validate_int_array,
)
from qrapid.core.errors import ContractError
from qrapid.core.types import DEFER, Allocation, AllocationInstance

GreedyOrder = Literal["fcfs", "edf", "priority"]
SCALE_1E6 = 1_000_000
MAX_SCALED_ABS_TERM = 10**12  # Keeps scaled integer sums well below signed 64-bit CP-SAT limits.


def validate_int_scalar(
    value: object,
    *,
    name: str,
    min_value: int | None = None,
    max_value: int | None = (1 << 64) - 1,
) -> int:
    """Validate Python int or NumPy integer scalar (rejecting bool, float, complex, str, overflow) (F-5)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ContractError(f"{name} must be an integer, got {value!r}")
    val = int(value)
    if min_value is not None and val < min_value:
        raise ContractError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ContractError(f"{name} overflows bound {max_value}, got {val}")
    return val


def validate_finite_float(value: object, *, name: str) -> float:
    """Validate that value is a non-bool, non-complex finite real number convertible to float64."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ContractError(f"{name} must be a real number, got {value!r}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ContractError(f"{name} overflows float64: {value!r}") from exc
    if not math.isfinite(val):
        raise ContractError(f"Non-finite {name}: {value!r}")
    return val


def validate_allocation_instance(inst: AllocationInstance) -> tuple[np.ndarray, np.ndarray, float | None, dict[int, int]]:
    """Validate structural, type, numeric-range, and backend-index invariants on an AllocationInstance."""
    if not isinstance(inst, AllocationInstance):
        raise ContractError(f"Expected AllocationInstance, got {type(inst)!r}")
    n_jobs = len(inst.jobs)
    if n_jobs < 1:
        raise ContractError("AllocationInstance must contain at least 1 job")
    if (
        len(inst.options) != n_jobs
        or len(inst.raw_cost) != n_jobs
        or len(inst.defer_cost) != n_jobs
        or len(inst.demand) != n_jobs
    ):
        raise ContractError("AllocationInstance per-job sequence lengths do not match len(jobs)")

    cap_arr = validate_int_array(inst.capacity, name="capacity", min_value=0)
    dem_arr = validate_int_array(inst.demand, name="demand", min_value=1)
    if cap_arr.shape[0] != len(inst.backend_idx):
        raise ContractError(f"capacity shape {cap_arr.shape} != ({len(inst.backend_idx)},)")
    g_budget = validate_global_budget(inst.global_budget)
    if g_budget is not None and g_budget > float(MAX_SCALED_ABS_TERM):
        raise ContractError(f"global_budget={g_budget} exceeds safe CP-SAT integer scaling limit {MAX_SCALED_ABS_TERM}")

    g_to_l = _resolve_local_index_map(int(cap_arr.shape[0]), inst.backend_idx)
    if len(g_to_l) != len(inst.backend_idx):
        raise ContractError("Duplicate global backend index in inst.backend_idx")

    for i in range(n_jobs):
        opts = inst.options[i]
        costs = inst.raw_cost[i]
        if len(opts) != len(costs):
            raise ContractError(f"Job {i}: len(raw_cost) != len(options)")
        d_cost = validate_finite_float(inst.defer_cost[i], name=f"defer_cost[{i}]")
        if abs(d_cost) > float(MAX_SCALED_ABS_TERM):
            raise ContractError(f"defer_cost[{i}]={d_cost} exceeds safe scaling limit")
        for o_idx, (opt, raw_c) in enumerate(zip(opts, costs)):
            c_val = validate_finite_float(raw_c, name=f"raw_cost[{i}][{o_idx}]")
            if abs(c_val) > float(MAX_SCALED_ABS_TERM):
                raise ContractError(f"raw_cost[{i}][{o_idx}]={c_val} exceeds safe scaling limit")
            cc_val = validate_finite_float(opt.client_cost, name=f"options[{i}][{o_idx}].client_cost")
            if abs(cc_val) > float(MAX_SCALED_ABS_TERM):
                raise ContractError(f"options[{i}][{o_idx}].client_cost={cc_val} exceeds safe scaling limit")
            if int(opt.backend_idx) not in g_to_l:
                raise ContractError(f"Job {i} option {o_idx} references unknown backend_idx={opt.backend_idx}")

    return cap_arr, dem_arr, g_budget, g_to_l


def compute_allocation_objective(inst: AllocationInstance, assign: Sequence[int]) -> float:
    """Recompute exact unscaled float64 planning objective for assign."""
    if len(assign) != len(inst.jobs):
        raise ContractError(f"assign length {len(assign)} != len(jobs) {len(inst.jobs)}")
    total = 0.0
    for i, choice in enumerate(assign):
        if choice == DEFER:
            total += float(inst.defer_cost[i])
        elif 0 <= choice < len(inst.options[i]):
            total += float(inst.raw_cost[i][choice])
        else:
            raise ContractError(f"Invalid option index {choice} for job {i}")
    return float(total)


def make_checked_allocation(inst: AllocationInstance, assign: list[int]) -> Allocation:
    """Build an Allocation with exact feasibility from check_allocation and exact float64 objective."""
    ok, _ = check_allocation(inst, assign)
    obj = compute_allocation_objective(inst, assign)
    return Allocation(assign=list(assign), feasible=bool(ok), objective=obj)


def map_policy_to_greedy_order(policy: str) -> GreedyOrder:
    """Map orchestrator/queue policies ('fcfs', 'edf', 'priority', 'priority_edf') to greedy order."""
    if policy == "priority_edf":
        return "priority"
    if policy in ("fcfs", "edf", "priority"):
        return policy  # type: ignore[return-value]
    raise ContractError(f"Unknown greedy order / queue policy: {policy!r}")
