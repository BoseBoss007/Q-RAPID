"""Round-level solver dispatch and deterministic CP-SAT / greedy / defer_all fallback (§10.3)."""

from __future__ import annotations

import logging
import time
from enum import Enum
from typing import Any, Literal

import numpy as np

from qrapid.allocation.feasibility import qubit_count
from qrapid.core.config import Config
from qrapid.core.errors import ContractError, InfeasibleInstance, QubitBudgetExceeded
from qrapid.core.seeding import derive_seed, make_rng
from qrapid.core.types import DEFER, AllocationInstance, RoundSolution, SolverTelemetry
from qrapid.quantum.ansatz import OptimizerDeviceSpec, device_edges, fixed_hea
from qrapid.quantum.decoder import decode_bits
from qrapid.quantum.qubo import QuboBuilder
from qrapid.quantum.sampling import best_feasible, rank_candidates
from qrapid.quantum.vqe import VQEConfig, build_fast_engine_for_device, run_vqe
from qrapid.solvers._common import make_checked_allocation, validate_allocation_instance
from qrapid.solvers.cpsat import solve_cpsat
from qrapid.solvers.heuristics import brute_force, greedy

logger = logging.getLogger(__name__)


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
    """Execute one round of layer-B allocation (§10.3; Phase 5 implements fixed-controller quantum_first)."""
    _ = surrogate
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

    t_greedy_0 = time.perf_counter()
    greedy_sol = greedy(inst)
    greedy_wall = float(time.perf_counter() - t_greedy_0)
    cpsat_seed = derive_seed(int(rng.integers(0, 2**31 - 1)), "cpsat", inst.now_tick)

    t_qubo = 0.0
    t_design = 0.0
    t_vqe = 0.0
    t_decode = 0.0
    cpsat_wall = 0.0
    n_circuit_evals = 0
    n_1q = 0
    n_2q = 0
    depth = 0
    p_alloc_feas: float | None = None
    p_qubo_consistent: float | None = None
    q_cand_feas: bool | None = None
    q_cand_obj: float | None = None
    c_scale = max(1.0, float(len(inst.jobs)))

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
        modelled_latency_s = float(cpsat_wall)
    else:
        route_int = 1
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
            modelled_latency_s = float(cpsat_wall)
        else:
            if n_req == 0:
                alloc, solver_used, fb_reason, cpsat_wall = _run_classical_chain(
                    inst,
                    cfg,
                    cpsat_seed,
                    primary_reason=FallbackReason.NO_FEASIBLE_CANDIDATE,
                    greedy_sol_obj=greedy_sol.objective,
                    greedy_sol=greedy_sol,
                )
                n_qubits_out = 0
                modelled_latency_s = float(cpsat_wall)
            else:
                t_q0 = time.perf_counter()
                qp = QuboBuilder(cfg.penalties, qubit_cap=int(cfg.qubit_cap_hard)).build(inst)
                t_qubo = float(time.perf_counter() - t_q0)
                n_qubits_out = int(qp.n)
                c_scale = max(1e-9, float(len(inst.jobs)) * max(1.0, float(qp.c_max)))

                budget = cfg.budgets[budget_level]
                opt_dev = (
                    controller.device
                    if controller is not None and isinstance(getattr(controller, "device", None), OptimizerDeviceSpec)
                    else OptimizerDeviceSpec(topology="ring", noise_level=0)
                )

                t_d0 = time.perf_counter()
                construction_evals = 0
                theta_warm: np.ndarray | None = None
                try:
                    if controller is not None and hasattr(controller, "design"):
                        design_rng = make_rng(derive_seed(int(rng.integers(0, 2**31 - 1)), "design", inst.now_tick))
                        spec, construction_evals, theta_warm = controller.design(qp, budget, opt_dev, design_rng)
                    elif controller == "fixed_hea_onehot" or (
                        isinstance(controller, str) and "onehot" in controller
                    ):
                        spec = fixed_hea(qp.n, 2, device_edges(opt_dev.topology, qp.n), init="onehot_w")
                    else:
                        spec = fixed_hea(qp.n, 2, device_edges(opt_dev.topology, qp.n), init="hadamard")
                    t_design = float(time.perf_counter() - t_d0)

                    rem_evals = max(1, int(budget.max_evals) - int(construction_evals))
                    vqe_seed = derive_seed(int(rng.integers(0, 2**31 - 1)), "vqe", inst.now_tick)
                    vqe_cfg = VQEConfig(
                        optimizer="cobyla",
                        mode="ideal",
                        max_evals=rem_evals,
                        shots_final=int(budget.shots_final),
                        time_limit_s=float(budget.time_limit_s),
                        seed=vqe_seed,
                    )
                    engine = build_fast_engine_for_device(qp.n, opt_dev, qp=qp)
                    t_v0 = time.perf_counter()
                    vqe_res = run_vqe(qp, spec, engine, vqe_cfg, make_rng(vqe_seed), theta0=theta_warm)
                    t_vqe = float(time.perf_counter() - t_v0)
                except Exception as exc:
                    t_design = float(time.perf_counter() - t_d0) if t_design == 0.0 else t_design
                    logger.warning("VQE route raised exception; invoking CP-SAT fallback: %s", exc)
                    alloc, solver_used, fb_reason, cpsat_wall = _run_classical_chain(
                        inst,
                        cfg,
                        cpsat_seed,
                        primary_reason=FallbackReason.VQE_EXCEPTION,
                        greedy_sol_obj=greedy_sol.objective,
                        greedy_sol=greedy_sol,
                    )
                    modelled_latency_s = float(cpsat_wall)
                else:
                    t_dec0 = time.perf_counter()
                    cands = rank_candidates(vqe_res.samples, qp, top_k=64)
                    q_best = best_feasible(cands)
                    t_decode = float(time.perf_counter() - t_dec0)

                    n_circuit_evals = int(construction_evals) + int(vqe_res.n_evals)
                    n_1q = int(vqe_res.counts["n_1q"])
                    n_2q = int(vqe_res.counts["n_2q"])
                    depth = int(vqe_res.counts["depth"])
                    p_alloc_feas = float(vqe_res.p_alloc_feas)
                    p_qubo_consistent = float(vqe_res.p_qubo_consistent)
                    q_cand_feas = q_best is not None
                    q_cand_obj = float(q_best.objective) if q_best is not None else None

                    timing = cfg.opt_device_timing
                    per_eval_s = float(timing.get("shots_per_eval", 1024)) * float(
                        timing.get("t_shot_s", 0.0005)
                    ) + float(timing.get("t_overhead_s", 0.3))
                    vqe_modelled_s = float(n_circuit_evals) * per_eval_s

                    if q_best is None:
                        reason = (
                            FallbackReason.VQE_TIMEOUT
                            if vqe_res.timed_out
                            else FallbackReason.NO_FEASIBLE_CANDIDATE
                        )
                        alloc, solver_used, fb_reason, cpsat_wall = _run_classical_chain(
                            inst,
                            cfg,
                            cpsat_seed,
                            primary_reason=reason,
                            greedy_sol_obj=greedy_sol.objective,
                            greedy_sol=greedy_sol,
                        )
                        modelled_latency_s = vqe_modelled_s + float(cpsat_wall)
                    elif (
                        quality_guard_tau is not None
                        and float(q_best.objective) - float(greedy_sol.objective)
                        > float(quality_guard_tau) * max(1.0, abs(float(greedy_sol.objective)))
                    ):
                        if greedy_sol.feasible:
                            alloc = greedy_sol
                            solver_used = "greedy"
                            fb_reason = FallbackReason.QUALITY_GUARD.value
                            modelled_latency_s = vqe_modelled_s + greedy_wall
                        elif inst.allow_defer:
                            alloc = make_checked_allocation(inst, [DEFER] * len(inst.jobs))
                            solver_used = "defer_all"
                            fb_reason = FallbackReason.QUALITY_GUARD.value
                            modelled_latency_s = vqe_modelled_s + greedy_wall
                        else:
                            raise InfeasibleInstance(
                                "Quality guard rejected VQE candidate and greedy is infeasible with allow_defer=False"
                            )
                    else:
                        alloc = decode_bits(q_best.bits, qp)
                        solver_used = "vqe"
                        fb_reason = FallbackReason.NONE.value
                        modelled_latency_s = vqe_modelled_s

    oracle_obj: float | None = None
    if benchmark_oracle:
        oracle_obj = _compute_oracle_objective(inst, cfg, n_qubits_cap=int(cfg.qubit_cap_hard))

    total_wall = float(time.perf_counter() - t_total_0)
    telemetry = _update_telemetry(
        prev_telemetry,
        fallback_reason=fb_reason,
        route_int=route_int,
        budget_level=budget_level,
        modelled_latency_s=modelled_latency_s,
        sol_obj=alloc.objective,
        greedy_obj=greedy_sol.objective,
        c_scale=c_scale,
        p_alloc_feas=p_alloc_feas,
    )

    return RoundSolution(
        allocation=alloc,
        solver_used=solver_used,
        solver_mode=mode,
        fallback_reason=fb_reason,
        n_qubits=n_qubits_out,
        budget_level=int(budget_level),
        n_circuit_evals=n_circuit_evals,
        n_1q=n_1q,
        n_2q=n_2q,
        depth=depth,
        p_alloc_feas=p_alloc_feas,
        p_qubo_consistent=p_qubo_consistent,
        quantum_candidate_feasible=q_cand_feas,
        quantum_candidate_objective=q_cand_obj,
        greedy_objective=float(greedy_sol.objective),
        oracle_objective=oracle_obj,
        modelled_latency_s=float(modelled_latency_s),
        laptop_wall_s={
            "instance": 0.0,
            "qubo": float(t_qubo),
            "design": float(t_design),
            "vqe": float(t_vqe),
            "decode": float(t_decode),
            "cpsat": float(cpsat_wall),
            "total": total_wall,
        },
        telemetry=telemetry,
    )
