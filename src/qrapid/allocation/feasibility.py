"""Capacity encoding classification, feasibility checking, and bitmask evaluation (§9.1, §14.3)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Sequence

import numpy as np

from qrapid.core.errors import ContractError
from qrapid.core.types import DEFER, AllocationInstance, OptionEstimate

if TYPE_CHECKING:
    from qrapid.quantum.qubo import VarRef

CapacityClass = Literal["none", "pairwise", "slack"]


def validate_global_budget(global_budget: Any) -> float | None:
    """Validate global_budget is None or a non-bool, non-complex, finite, non-negative real number."""
    if global_budget is None:
        return None
    if isinstance(global_budget, bool) or not isinstance(global_budget, (int, float, np.integer, np.floating)):
        raise ContractError(f"Invalid global_budget: expected None or float >= 0, got {global_budget!r}")
    try:
        val = float(global_budget)
    except OverflowError as exc:
        raise ContractError(f"Invalid global_budget: numeric overflow for {global_budget!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ContractError(f"Invalid global_budget: expected finite >= 0.0, got {val!r}")
    return val


def validate_int_array(values: Any, *, name: str, min_value: int) -> np.ndarray:
    """Validate a 1D integer array (rejecting bool, complex, float/fractional, int64 overflow, or values < min_value)."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ContractError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        if arr.dtype == np.bool_ or not (
            np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
        ):
            raise ContractError(f"{name} has invalid dtype {arr.dtype!r}")
        return np.zeros(0, dtype=np.int64)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ContractError(f"{name} must have integer dtype (no float/bool/complex truncation), got dtype={arr.dtype!r}")
    if np.issubdtype(arr.dtype, np.unsignedinteger) and np.any(arr > np.iinfo(np.int64).max):
        raise ContractError(f"{name} exceeds int64 range: {arr.tolist()}")
    out = arr.astype(np.int64)
    if np.any(out < min_value):
        raise ContractError(f"{name} values must be >= {min_value}, got {out.tolist()}")
    return out


def _resolve_local_index_map(
    n_local: int,
    backend_idx: Sequence[int] | None,
) -> dict[int, int]:
    if backend_idx is None:
        return {j: j for j in range(n_local)}
    if len(backend_idx) != n_local:
        raise ContractError(f"backend_idx length {len(backend_idx)} != capacity length {n_local}")
    return {int(g): j for j, g in enumerate(backend_idx)}


def _jobs_using_backends(
    options_by_job: list[list[OptionEstimate]],
    capacity: np.ndarray,
    demand: np.ndarray,
    backend_idx: Sequence[int] | None = None,
) -> list[list[int]]:
    cap_arr = np.asarray(capacity)
    dem_arr = np.asarray(demand)
    if len(options_by_job) != len(dem_arr):
        raise ContractError(f"demand length {len(dem_arr)} != options_by_job length {len(options_by_job)}")

    n_local = int(cap_arr.shape[0])
    g_to_l = _resolve_local_index_map(n_local, backend_idx)
    jobs_per_backend: list[list[int]] = [[] for _ in range(n_local)]

    for i, job_opts in enumerate(options_by_job):
        seen_local: set[int] = set()
        for opt in job_opts:
            g_b = int(opt.backend_idx)
            if g_b not in g_to_l:
                raise ContractError(f"Option backend_idx={g_b} not in local backend map")
            j = g_to_l[g_b]
            if j not in seen_local:
                seen_local.add(j)
                jobs_per_backend[j].append(i)
    return jobs_per_backend


def _backend_pairwise_exact(demands_j: list[int], cap_j: int) -> bool:
    """Return True iff every subset exceeding cap_j contains a pairwise conflict."""
    if cap_j < 0:
        raise ContractError(f"Backend capacity must be non-negative, got {cap_j}")
    if any(q <= 0 for q in demands_j):
        raise ContractError(f"All job demands must be positive integers, got {demands_j}")

    m = len(demands_j)
    if sum(demands_j) <= cap_j:
        return True
    if m > 20:
        raise ContractError(f"Too many jobs ({m}) for subset pairwise exactness enumeration")

    for mask in range(1, 1 << m):
        subset = [demands_j[idx] for idx in range(m) if (mask >> idx) & 1]
        if sum(subset) <= cap_j:
            continue
        k = len(subset)
        has_pair = False
        for a in range(k):
            for b in range(a + 1, k):
                if subset[a] + subset[b] > cap_j:
                    has_pair = True
                    break
            if has_pair:
                break
        if not has_pair:
            return False
    return True


def capacity_pairwise_is_exact(
    options_by_job: list[list[OptionEstimate]],
    capacity: np.ndarray,
    demand: np.ndarray,
    *,
    backend_idx: Sequence[int] | None = None,
) -> bool:
    """Return True iff pairwise penalties exactly capture capacity on every local backend (§9.1, §14.3)."""
    cap_arr = validate_int_array(capacity, name="capacity", min_value=0)
    dem_arr = validate_int_array(demand, name="demand", min_value=1)
    jobs_per_backend = _jobs_using_backends(options_by_job, cap_arr, dem_arr, backend_idx=backend_idx)
    for j, job_indices in enumerate(jobs_per_backend):
        demands_j = [int(dem_arr[i]) for i in job_indices]
        if not _backend_pairwise_exact(demands_j, int(cap_arr[j])):
            return False
    return True


def plan_capacity_encoding(
    options_by_job: list[list[OptionEstimate]],
    capacity: np.ndarray,
    demand: np.ndarray,
    *,
    backend_idx: Sequence[int] | None = None,
    capacity_mode: Literal["auto", "pairwise", "slack"] = "auto",
) -> dict[int, CapacityClass]:
    """Classify each local backend j as 'none', 'pairwise', or 'slack' (§14.3).

    Safeguard: raises ContractError if capacity_mode='pairwise' on any binding backend
    where pairwise encoding is not mathematically exact.
    """
    if capacity_mode not in ("auto", "pairwise", "slack"):
        raise ContractError(f"Unknown capacity_mode: {capacity_mode!r}")

    cap_arr = validate_int_array(capacity, name="capacity", min_value=0)
    dem_arr = validate_int_array(demand, name="demand", min_value=1)
    jobs_per_backend = _jobs_using_backends(options_by_job, cap_arr, dem_arr, backend_idx=backend_idx)

    plan: dict[int, CapacityClass] = {}
    for j, job_indices in enumerate(jobs_per_backend):
        cap_j = int(cap_arr[j])
        demands_j = [int(dem_arr[i]) for i in job_indices]
        if sum(demands_j) <= cap_j:
            plan[j] = "none"
            continue

        is_exact = _backend_pairwise_exact(demands_j, cap_j)
        if capacity_mode == "slack":
            plan[j] = "slack"
        elif capacity_mode == "pairwise":
            if not is_exact:
                raise ContractError(
                    f"Pairwise capacity encoding is invalid/inexact for backend {j} "
                    f"(Q_j={cap_j}, demands={demands_j}); select 'auto' or 'slack'."
                )
            plan[j] = "pairwise"
        else:
            plan[j] = "pairwise" if is_exact else "slack"
    return plan


def slack_bit_count(capacity_j: int) -> int:
    """Return number of binary slack qubits L_j = ceil(log2(Q_j + 1)) for Q_j >= 0."""
    if isinstance(capacity_j, bool) or not isinstance(capacity_j, (int, np.integer)):
        raise ContractError(f"Capacity must be an integer >= 0, got {capacity_j!r}")
    cap_val = int(capacity_j)
    if cap_val < 0:
        raise ContractError(f"Negative capacity {cap_val}")
    return int(math.ceil(math.log2(cap_val + 1)))


def qubit_count(
    options_by_job: list[list[OptionEstimate]],
    capacity: np.ndarray,
    demand: np.ndarray,
    allow_defer: bool,
    *,
    backend_idx: Sequence[int] | None = None,
    capacity_mode: Literal["auto", "pairwise", "slack"] = "auto",
) -> int:
    """Compute exact QUBO qubit count including assignment, DEFER, and slack bits (§14.3)."""
    cap_arr = validate_int_array(capacity, name="capacity", min_value=0)
    dem_arr = validate_int_array(demand, name="demand", min_value=1)
    enc = plan_capacity_encoding(
        options_by_job,
        cap_arr,
        dem_arr,
        backend_idx=backend_idx,
        capacity_mode=capacity_mode,
    )
    n_x = sum(len(opts) + (1 if allow_defer else 0) for opts in options_by_job)
    n_slack = sum(slack_bit_count(int(cap_arr[j])) for j, mode in enc.items() if mode == "slack")
    return int(n_x + n_slack)


def check_allocation(inst: AllocationInstance, assign: list[int]) -> tuple[bool, list[str]]:
    """Verify hard allocation constraints: one choice/job, capacity, global_budget (§14.3)."""
    reasons: list[str] = []
    n_jobs = len(inst.jobs)
    if len(assign) != n_jobs:
        return False, [f"assign length {len(assign)} != {n_jobs}"]

    cap_arr = validate_int_array(inst.capacity, name="capacity", min_value=0)
    dem_arr = validate_int_array(inst.demand, name="demand", min_value=1)
    if len(dem_arr) != n_jobs:
        raise ContractError(f"demand length {len(dem_arr)} != len(jobs) {n_jobs}")
    g_budget = validate_global_budget(inst.global_budget)

    n_local = int(cap_arr.shape[0])
    g_to_l = _resolve_local_index_map(n_local, inst.backend_idx)

    used = np.zeros(n_local, dtype=np.int64)
    total_client_cost = 0.0

    for i, choice in enumerate(assign):
        if choice == DEFER:
            if not inst.allow_defer:
                reasons.append(f"job {i}: DEFER selected with allow_defer=False")
            continue
        if not (0 <= choice < len(inst.options[i])):
            reasons.append(f"job {i}: invalid option index {choice}")
            continue
        opt = inst.options[i][choice]
        if int(opt.backend_idx) not in g_to_l:
            reasons.append(f"job {i}: backend {opt.backend_idx} not in candidate local backends")
            continue
        local_j = g_to_l[int(opt.backend_idx)]
        used[local_j] += int(dem_arr[i])
        total_client_cost += float(opt.client_cost)

    for j in range(n_local):
        if used[j] > cap_arr[j]:
            reasons.append(f"backend {j}: used {int(used[j])} > capacity {int(cap_arr[j])}")

    if g_budget is not None and total_client_cost > g_budget + 1e-12:
        reasons.append(
            f"global_budget exceeded: {total_client_cost:.6f} > {g_budget:.6f}"
        )

    return len(reasons) == 0, reasons


def feasible_mask_bits(
    inst: AllocationInstance,
    var_index: list[VarRef],
    n: int,
) -> np.ndarray:
    """Return (2**n,) bool mask of allocation feasibility (ignoring slack bits) (§9.1, §14.3)."""
    from qrapid.quantum.qubo import bits_matrix

    bits = bits_matrix(n)
    n_states = bits.shape[0]
    n_jobs = len(inst.jobs)
    cap_arr = validate_int_array(inst.capacity, name="capacity", min_value=0)
    dem_arr = validate_int_array(inst.demand, name="demand", min_value=1)
    if len(dem_arr) != n_jobs:
        raise ContractError(f"demand length {len(dem_arr)} != len(jobs) {n_jobs}")
    g_budget = validate_global_budget(inst.global_budget)

    n_local = int(cap_arr.shape[0])
    g_to_l = _resolve_local_index_map(n_local, inst.backend_idx)

    mask = np.ones(n_states, dtype=bool)
    job_sums = [np.zeros(n_states, dtype=np.int64) for _ in range(n_jobs)]
    used_by_backend = [np.zeros(n_states, dtype=np.int64) for _ in range(n_local)]
    total_cost = np.zeros(n_states, dtype=np.float64)

    for k, ref in enumerate(var_index):
        if ref.kind != "x":
            continue
        assert ref.job is not None and ref.opt is not None
        i = int(ref.job)
        opt_idx = int(ref.opt)
        col = bits[:, k].astype(np.int64)
        job_sums[i] += col
        if opt_idx == DEFER:
            if not inst.allow_defer:
                mask &= col == 0
            continue
        opt = inst.options[i][opt_idx]
        local_j = g_to_l[int(opt.backend_idx)]
        used_by_backend[local_j] += int(dem_arr[i]) * col
        if g_budget is not None:
            total_cost += float(opt.client_cost) * col.astype(np.float64)

    for i in range(n_jobs):
        mask &= job_sums[i] == 1
    for j in range(n_local):
        mask &= used_by_backend[j] <= int(cap_arr[j])
    if g_budget is not None:
        mask &= total_cost <= g_budget + 1e-12
    return mask
