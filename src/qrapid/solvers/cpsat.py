"""Exact OR-Tools CP-SAT classical solver for AllocationInstance (§10.2, ADR-0003)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

from qrapid.allocation.feasibility import check_allocation
from qrapid.core.errors import ContractError
from qrapid.core.types import DEFER, Allocation, AllocationInstance
from qrapid.solvers._common import (
    SCALE_1E6,
    compute_allocation_objective,
    validate_allocation_instance,
    validate_finite_float,
    validate_int_scalar,
)

SolveStatus = Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "TIMEOUT", "ERROR"]


@dataclass
class SolveResult:
    """Result container for classical CP-SAT allocation solves (§10.2)."""

    allocation: Allocation | None
    objective: float | None
    status: SolveStatus
    wall_time_s: float
    solver: str


def _import_cp_model() -> tuple[Any, str]:
    """Import OR-Tools cp_model and query installed version (separable for missing-dep tests)."""
    import importlib.metadata
    from ortools.sat.python import cp_model

    try:
        ver = importlib.metadata.version("ortools")
    except Exception:
        ver = "unknown"
    return cp_model, ver


def solve_cpsat(
    inst: AllocationInstance,
    time_limit_s: float = 1.0,
    num_workers: int = 1,
    seed: int = 0,
) -> SolveResult:
    """Solve AllocationInstance with OR-Tools CP-SAT (§10.2, conservative 1e6 budget scaling per ADR-0003)."""
    t_limit = validate_finite_float(time_limit_s, name="time_limit_s")
    if t_limit <= 0.0:
        raise ContractError(f"time_limit_s must be > 0, got {time_limit_s!r}")
    workers_i = validate_int_scalar(num_workers, name="num_workers", min_value=1, max_value=(1 << 31) - 1)
    seed_i = validate_int_scalar(seed, name="seed", min_value=-(1 << 63), max_value=(1 << 64) - 1)

    cap_arr, dem_arr, g_budget, g_to_l = validate_allocation_instance(inst)

    t0 = time.perf_counter()

    # Fast structural infeasibility check before touching solver backend
    for i in range(len(inst.jobs)):
        if not inst.allow_defer and len(inst.options[i]) == 0:
            return SolveResult(
                allocation=None,
                objective=None,
                status="INFEASIBLE",
                wall_time_s=float(time.perf_counter() - t0),
                solver="ortools_cpsat:structural",
            )

    try:
        cp_model, ver = _import_cp_model()
    except ImportError as exc:
        return SolveResult(
            allocation=None,
            objective=None,
            status="ERROR",
            wall_time_s=float(time.perf_counter() - t0),
            solver=f"ortools_cpsat:unavailable:{exc}",
        )

    solver_tag = f"ortools_cpsat:{ver}"
    try:
        model = cp_model.CpModel()
        n_jobs = len(inst.jobs)
        n_local = len(inst.backend_idx)

        x_vars: dict[tuple[int, int], Any] = {}
        obj_terms: list[Any] = []
        backend_loads: list[list[Any]] = [[] for _ in range(n_local)]
        budget_terms: list[Any] = []

        for i in range(n_jobs):
            row_vars: list[Any] = []
            q_i = int(dem_arr[i])
            for o_idx, opt in enumerate(inst.options[i]):
                var = model.NewBoolVar(f"x_{i}_{o_idx}")
                x_vars[(i, o_idx)] = var
                row_vars.append(var)

                scaled_obj = int(round(float(inst.raw_cost[i][o_idx]) * SCALE_1E6))
                obj_terms.append(scaled_obj * var)

                local_j = g_to_l[int(opt.backend_idx)]
                backend_loads[local_j].append(q_i * var)

                if g_budget is not None:
                    # Conservative upward integer rounding ensures integer constraint never relaxes float budget.
                    scaled_cost = int(math.ceil(float(opt.client_cost) * SCALE_1E6 - 1e-12))
                    budget_terms.append(scaled_cost * var)

            if inst.allow_defer:
                vd = model.NewBoolVar(f"x_{i}_defer")
                x_vars[(i, DEFER)] = vd
                row_vars.append(vd)
                scaled_defer = int(round(float(inst.defer_cost[i]) * SCALE_1E6))
                obj_terms.append(scaled_defer * vd)

            model.AddExactlyOne(row_vars)

        for j, loads in enumerate(backend_loads):
            if loads:
                model.Add(sum(loads) <= int(cap_arr[j]))

        if g_budget is not None and budget_terms:
            rhs_budget = int(math.floor(float(g_budget) * SCALE_1E6 + 1e-12))
            model.Add(sum(budget_terms) <= rhs_budget)

        model.Minimize(sum(obj_terms))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(t_limit)
        solver.parameters.num_search_workers = int(workers_i)
        # OR-Tools SatParameters.random_seed requires a signed 32-bit C++ integer; fold 64-bit derive_seed deterministically.
        solver.parameters.random_seed = int(seed_i) & 0x7FFFFFFF

        raw_status = solver.Solve(model)
        wall = float(time.perf_counter() - t0)

        if raw_status == cp_model.OPTIMAL:
            status: SolveStatus = "OPTIMAL"
        elif raw_status == cp_model.FEASIBLE:
            status = "FEASIBLE"
        elif raw_status == cp_model.INFEASIBLE:
            return SolveResult(
                allocation=None,
                objective=None,
                status="INFEASIBLE",
                wall_time_s=wall,
                solver=solver_tag,
            )
        elif raw_status == cp_model.UNKNOWN:
            return SolveResult(
                allocation=None,
                objective=None,
                status="TIMEOUT",
                wall_time_s=wall,
                solver=solver_tag,
            )
        else:
            return SolveResult(
                allocation=None,
                objective=None,
                status="ERROR",
                wall_time_s=wall,
                solver=f"{solver_tag}:status_{raw_status}",
            )

        assign: list[int] = []
        for i in range(n_jobs):
            chosen = DEFER
            found = False
            for o_idx in range(len(inst.options[i])):
                if solver.Value(x_vars[(i, o_idx)]) == 1:
                    chosen = o_idx
                    found = True
                    break
            if not found and inst.allow_defer and solver.Value(x_vars[(i, DEFER)]) == 1:
                chosen = DEFER
                found = True
            if not found:
                return SolveResult(
                    allocation=None,
                    objective=None,
                    status="ERROR",
                    wall_time_s=wall,
                    solver=f"{solver_tag}:incomplete_solution",
                )
            assign.append(chosen)

        # Always verify unscaled feasibility and recompute float64 objective (§10.2, ADR-0003)
        ok, _ = check_allocation(inst, assign)
        exact_obj = compute_allocation_objective(inst, assign)
        alloc = Allocation(assign=assign, feasible=bool(ok), objective=exact_obj)
        if not ok:
            return SolveResult(
                allocation=alloc,
                objective=exact_obj,
                status="ERROR",
                wall_time_s=wall,
                solver=f"{solver_tag}:unscaled_infeasible",
            )
        return SolveResult(
            allocation=alloc,
            objective=exact_obj,
            status=status,
            wall_time_s=wall,
            solver=solver_tag,
        )
    except Exception as exc:
        return SolveResult(
            allocation=None,
            objective=None,
            status="ERROR",
            wall_time_s=float(time.perf_counter() - t0),
            solver=f"{solver_tag}:exception:{type(exc).__name__}:{exc}",
        )
