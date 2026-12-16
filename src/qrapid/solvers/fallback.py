"""Round-level solver dispatch and deterministic CP-SAT / greedy / defer_all fallback (§10.3)."""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Literal

import numpy as np

from qrapid.allocation.feasibility import qubit_count
from qrapid.core.config import Config
from qrapid.core.errors import ContractError, InfeasibleInstance, QubitBudgetExceeded
from qrapid.core.seeding import derive_seed
from qrapid.core.types import DEFER, AllocationInstance, RoundSolution, SolverTelemetry
from qrapid.quantum.qubo import QuboBuilder
from qrapid.solvers._common import make_checked_allocation, validate_allocation_instance
from qrapid.solvers.cpsat import solve_cpsat
from qrapid.solvers.heuristics import brute_force, greedy


class FallbackReason(str, Enum):
    """Exact fallback trigger reasons specified in V2 §10.3."""

    NONE = "none"
    PPO_CLASSICAL_ONLY = "ppo_classical_only"
    QUBIT_CAP = "qubit_cap_exceeded"
    NO_FEASIBLE_CANDIDATE = "no_feasible_candidate"
    VQE_TIMEOUT = "vqe_timeout"
    VQE_EXCEPTION = "vqe_exception"
    QUALITY_GUARD = "quality_guard"
    SURROGATE_REJECT = "surrogate_reject"
    CPSAT_FAILED_GREEDY = "cpsat_failed_use_greedy"


def _default_telemetry() -> SolverTelemetry:
    return SolverTelemetry(
        fallback_rate_ema=0.0,
        p_alloc_feas_ema=1.0,
        opt_latency_ema_ticks=0.0,
        gap_vs_greedy_ema=0.0,
        last_route=0,
        last_budget=1,
    )


def _update_telemetry(
    prev: SolverTelemetry | None,
    *,
    fallback_reason: str,
    route_int: int,
    budget_level: int,
    modelled_latency_s: float,
    sol_obj: float,
    greedy_obj: float,
    c_scale: float,
    p_alloc_feas: float | None,
) -> SolverTelemetry:
    base = prev if prev is not None else _default_telemetry()
    alpha = 0.1
    is_failure_fb = fallback_reason not in (
        FallbackReason.NONE.value,
        FallbackReason.PPO_CLASSICAL_ONLY.value,
    )
    fb_val = 1.0 if is_failure_fb else 0.0
    p_feas_val = base.p_alloc_feas_ema if p_alloc_feas is None else float(p_alloc_feas)
    lat_ticks = float(modelled_latency_s) / 60.0
    raw_gap = (float(greedy_obj) - float(sol_obj)) / max(1e-9, float(c_scale))
    gap_clipped = float(np.clip(raw_gap, -1.0, 1.0))

    return SolverTelemetry(
        fallback_rate_ema=(1.0 - alpha) * base.fallback_rate_ema + alpha * fb_val,
        p_alloc_feas_ema=(1.0 - alpha) * base.p_alloc_feas_ema + alpha * p_feas_val,
        opt_latency_ema_ticks=(1.0 - alpha) * base.opt_latency_ema_ticks + alpha * lat_ticks,
        gap_vs_greedy_ema=(1.0 - alpha) * base.gap_vs_greedy_ema + alpha * gap_clipped,
        last_route=int(route_int),
        last_budget=int(budget_level),
    )


def _compute_oracle_objective(inst: AllocationInstance, cfg: Config, *, n_qubits_cap: int) -> float | None:
    """Evaluation-only oracle objective (never exposed to agent policies)."""
    n_needed = qubit_count(
        inst.options,
        inst.capacity,
        inst.demand,
        inst.allow_defer,
        backend_idx=inst.backend_idx,
        capacity_mode=cfg.penalties.capacity_mode,
    )
    if n_needed <= n_qubits_cap:
        qp = QuboBuilder(cfg.penalties, qubit_cap=n_qubits_cap).build(inst)
        _, oracle_val = brute_force(qp)
        return float(oracle_val)
    res = solve_cpsat(inst, time_limit_s=max(2.0, float(cfg.cpsat_time_limit_s)), num_workers=1, seed=0)
    return float(res.objective) if res.status in ("OPTIMAL", "FEASIBLE") and res.objective is not None else None


def _run_classical_chain(
    inst: AllocationInstance,
    cfg: Config,
    seed: int,
    *,
    primary_reason: FallbackReason,
    greedy_sol_obj: float,
    greedy_sol: Any,
) -> tuple[Any, Literal["cpsat", "greedy", "defer_all"], str, float]:
    """Execute CP-SAT -> greedy -> defer_all fallback chain."""
    res = solve_cpsat(
        inst,
        time_limit_s=float(cfg.cpsat_time_limit_s),
        num_workers=1,
        seed=int(seed),
    )
    if res.status in ("OPTIMAL", "FEASIBLE") and res.allocation is not None and res.allocation.feasible:
        return res.allocation, "cpsat", primary_reason.value, float(res.wall_time_s)

    if greedy_sol.feasible:
        return greedy_sol, "greedy", FallbackReason.CPSAT_FAILED_GREEDY.value, float(res.wall_time_s)

    if inst.allow_defer:
        defer_alloc = make_checked_allocation(inst, [DEFER] * len(inst.jobs))
        return defer_alloc, "defer_all", FallbackReason.CPSAT_FAILED_GREEDY.value, float(res.wall_time_s)

    raise InfeasibleInstance("CP-SAT failed, greedy is infeasible, and allow_defer=False precludes DEFER-all.")


def solve_round(
    inst: AllocationInstance,
    route: Literal["classical", "quantum_first"],
    budget_level: int,
    cfg: Config,
    controller: Any,
    rng: np.random.Generator,
    *,
    quality_guard_tau: float | None = None,
    benchmark_oracle: bool = False,
    mode: Literal["real", "surrogate"] = "real",
    surrogate: Any = None,
    prev_telemetry: SolverTelemetry | None = None,
) -> RoundSolution:
    """Execute one round of layer-B allocation (§10.3; Phase 4 implements classical & qubit-cap branches)."""
    _ = (controller, quality_guard_tau, surrogate)
    t_total_0 = time.perf_counter()

    if route not in ("classical", "quantum_first"):
        raise ContractError(f"Unknown route: {route!r}")
    if mode not in ("real", "surrogate"):
        raise ContractError(f"Unknown solver mode: {mode!r}")
    if not isinstance(rng, np.random.Generator):
        raise ContractError(f"Expected np.random.Generator, got {type(rng)!r}")
    if budget_level not in cfg.budgets:
        raise ContractError(f"Unknown budget_level={budget_level!r}; valid={sorted(cfg.budgets.keys())}")
    validate_allocation_instance(inst)

    if mode == "surrogate":
        raise NotImplementedError("Surrogate solver mode requires Phase 7 surrogate module.")

    greedy_sol = greedy(inst)
    cpsat_seed = derive_seed(int(rng.integers(0, 2**31 - 1)), "cpsat", inst.now_tick)

    if route == "classical":
        alloc, solver_used, fb_reason, cpsat_wall = _run_classical_chain(
            inst,
            cfg,
            cpsat_seed,
            primary_reason=FallbackReason.PPO_CLASSICAL_ONLY,
            greedy_sol_obj=greedy_sol.objective,
            greedy_sol=greedy_sol,
        )
        n_qubits_out = 0
        route_int = 0
    else:
        # route == "quantum_first": check hard qubit cap first (§10.3 step 2)
        try:
            n_req = qubit_count(
                inst.options,
                inst.capacity,
                inst.demand,
                inst.allow_defer,
                backend_idx=inst.backend_idx,
                capacity_mode=cfg.penalties.capacity_mode,
            )
            if n_req > int(cfg.qubit_cap_hard):
                raise QubitBudgetExceeded(n_req, int(cfg.qubit_cap_hard))
        except QubitBudgetExceeded:
            alloc, solver_used, fb_reason, cpsat_wall = _run_classical_chain(
                inst,
                cfg,
                cpsat_seed,
                primary_reason=FallbackReason.QUBIT_CAP,
                greedy_sol_obj=greedy_sol.objective,
                greedy_sol=greedy_sol,
            )
            n_qubits_out = int(n_req) if "n_req" in locals() else int(cfg.qubit_cap_hard) + 1
            route_int = 1
        else:
            raise NotImplementedError(
                "Live quantum_first VQE execution within qubit_cap_hard requires Phase 5 VQE/sampling modules."
            )

    oracle_obj: float | None = None
    if benchmark_oracle:
        oracle_obj = _compute_oracle_objective(inst, cfg, n_qubits_cap=int(cfg.qubit_cap_hard))

    total_wall = float(time.perf_counter() - t_total_0)
    # Approximate cost normalisation scale for telemetry EMA when QUBO isn't built on classical route
    c_scale = max(1.0, float(len(inst.jobs)))
    telemetry = _update_telemetry(
        prev_telemetry,
        fallback_reason=fb_reason,
        route_int=route_int,
        budget_level=budget_level,
        modelled_latency_s=cpsat_wall,
        sol_obj=alloc.objective,
        greedy_obj=greedy_sol.objective,
        c_scale=c_scale,
        p_alloc_feas=None,
    )

    return RoundSolution(
        allocation=alloc,
        solver_used=solver_used,
        solver_mode=mode,
        fallback_reason=fb_reason,
        n_qubits=n_qubits_out,
        budget_level=int(budget_level),
        n_circuit_evals=0,
        n_1q=0,
        n_2q=0,
        depth=0,
        p_alloc_feas=None,
        p_qubo_consistent=None,
        quantum_candidate_feasible=None,
        quantum_candidate_objective=None,
        greedy_objective=float(greedy_sol.objective),
        oracle_objective=oracle_obj,
        modelled_latency_s=float(cpsat_wall),
        laptop_wall_s={
            "instance": 0.0,
            "qubo": 0.0,
            "design": 0.0,
            "vqe": 0.0,
            "decode": 0.0,
            "cpsat": float(cpsat_wall),
            "total": total_wall,
        },
        telemetry=telemetry,
    )
