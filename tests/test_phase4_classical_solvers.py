"""Gate 4 acceptance suite: classical solvers, heuristics, fallback, stats, Pareto, and M1 (§20, ADR-0003)."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats as scipy_stats

from qrapid.allocation.costs import compute_defer_cost
from qrapid.allocation.feasibility import qubit_count
from qrapid.allocation.model import build_instance
from qrapid.baselines.schedulers import load_objective_preset
from qrapid.core.config import PenaltyConfig, load_config
from qrapid.core.constants import MAX_ELIGIBLE_PER_JOB, QUBIT_CAP_HARD
from qrapid.core.errors import ContractError, InfeasibleInstance, QubitBudgetExceeded
from qrapid.core.seeding import make_rng
from qrapid.core.types import DEFER, Allocation, AllocationInstance, Job, OptionEstimate, RewardConfig
from qrapid.envs.backends import BackendModel, load_catalog
from qrapid.envs.qaas_sim import TickSummary
from qrapid.envs.traces import generate_trace
from qrapid.metrics.collectors import EpisodeMetrics, compute_joint_reward_tick, load_reward_scales
from qrapid.metrics.pareto import hypervolume, pareto_front
from qrapid.metrics.stats import (
    bootstrap_ci,
    brier,
    cliffs_delta_paired,
    cohens_dz,
    hodges_lehmann_shift,
    holm_bonferroni,
    jain_fairness,
    paired_wilcoxon,
    reliability_curve,
)
from qrapid.metrics.tables import verify_rows_hygiene
from qrapid.quantum.qubo import QuboBuilder
from qrapid.solvers import (
    FallbackReason,
    SolveResult,
    brute_force,
    greedy,
    local_search,
    random_sampling,
    solve_cpsat,
    solve_round,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_job(
    job_id: int,
    *,
    arrival_tick: int = 0,
    deadline_tick: int = 20,
    budget: float = 50.0,
    priority: int = 1,
    n_qubits: int = 4,
) -> Job:
    return Job(
        job_id=job_id,
        arrival_tick=arrival_tick,
        n_qubits=n_qubits,
        depth=20,
        n_1q=40,
        n_2q=15,
        shots=2048,
        deadline_tick=deadline_tick,
        budget=budget,
        min_fidelity=0.5,
        priority=priority,
        classical_ok=True,
    )


def _make_opt(backend_idx: int, *, client_cost: float = 5.0, completion_tick: float = 4.0) -> OptionEstimate:
    return OptionEstimate(
        backend_idx=backend_idx,
        exec_ticks=2.0,
        exec_sigma_ticks=0.2,
        wait_ticks=0.0,
        completion_tick=completion_tick,
        completion_sigma=0.3,
        client_cost=client_cost,
        energy=10.0,
        est_fidelity=0.9,
        fid_sigma=0.01,
        p_late=0.02,
        p_fid=0.02,
        p_budget=0.01,
        p_viol=0.05,
        op_cost=1.0,
        provider_profit=2.0,
        free_slots_after=1,
    )


def _random_feasible_instance(
    rng: np.random.Generator,
    *,
    allow_defer: bool = True,
    with_budget: bool = False,
    max_qubits: int = 14,
) -> AllocationInstance:
    for _ in range(100):
        n_b = int(rng.integers(1, 4))
        b_idx = list(range(n_b))
        cap = rng.integers(1, 5, size=n_b, dtype=np.int64)
        n_jobs = int(rng.integers(2, 5))
        jobs = [
            _make_job(
                i,
                arrival_tick=int(rng.integers(0, 5)),
                deadline_tick=int(rng.integers(10, 40)),
                budget=40.0,
                priority=int(rng.integers(1, 4)),
            )
            for i in range(n_jobs)
        ]
        demand = rng.integers(1, 3, size=n_jobs, dtype=np.int64)
        options: list[list[OptionEstimate]] = []
        raw_cost: list[list[float]] = []
        defer_cost: list[float] = []
        for i in range(n_jobs):
            k_opts = int(rng.integers(1, min(3, n_b) + 1))
            chosen_b = sorted(int(x) for x in rng.choice(n_b, size=k_opts, replace=False))
            options.append([_make_opt(b, client_cost=float(rng.uniform(2.0, 12.0))) for b in chosen_b])
            raw_cost.append([float(rng.uniform(0.05, 1.2)) for _ in chosen_b])
            defer_cost.append(float(rng.uniform(1.0, 2.0)))
        if qubit_count(options, cap, demand, allow_defer, backend_idx=b_idx) > max_qubits:
            continue
        g_budget = float(rng.uniform(8.0, 30.0)) if with_budget else None
        inst = AllocationInstance(
            jobs=jobs,
            backend_idx=b_idx,
            options=options,
            raw_cost=raw_cost,
            defer_cost=defer_cost,
            capacity=cap,
            demand=demand,
            global_budget=g_budget,
            now_tick=2,
            allow_defer=allow_defer,
            meta={},
        )
        # Ensure feasible if allow_defer=False
        if allow_defer or greedy(inst).feasible or random_sampling(inst, 50, rng).feasible:
            return inst
    raise RuntimeError("Failed to generate bounded random instance")


def _bruteforce_hv_grid(points: np.ndarray, ref: np.ndarray) -> float:
    """Independent brute-force coordinate-grid hyperrectangle union in d <= 5."""
    valid = points[np.all(points < ref[None, :], axis=1)]
    if valid.shape[0] == 0:
        return 0.0
    d = valid.shape[1]
    coords_per_dim = [np.unique(np.concatenate([valid[:, k], [ref[k]]])) for k in range(d)]
    total = 0.0
    import itertools

    ranges = [range(len(c) - 1) for c in coords_per_dim]
    for idxs in itertools.product(*ranges):
        lo = np.array([coords_per_dim[k][idx] for k, idx in enumerate(idxs)], dtype=np.float64)
        hi = np.array([coords_per_dim[k][idx + 1] for k, idx in enumerate(idxs)], dtype=np.float64)
        if np.any(np.all(valid <= lo[None, :], axis=1)):
            total += float(np.prod(hi - lo))
    return float(total)


@pytest.mark.gate4
def test_cpsat_matches_brute_force_500_instances() -> None:
    rng = make_rng(401)
    p_cfg = PenaltyConfig()
    builder = QuboBuilder(p_cfg, qubit_cap=QUBIT_CAP_HARD)

    for idx in range(500):
        with_budget = (idx % 3 == 0)
        allow_defer = (idx % 5 != 0)
        inst = _random_feasible_instance(rng, allow_defer=allow_defer, with_budget=with_budget, max_qubits=14)
        qp = builder.build(inst)
        bf_alloc, bf_obj = brute_force(qp)
        res = solve_cpsat(inst, time_limit_s=2.0, num_workers=1, seed=idx)
        assert res.status == "OPTIMAL"
        assert res.allocation is not None and res.allocation.feasible
        assert res.objective is not None
        assert abs(res.objective - bf_obj) <= 1e-9
        assert abs(res.allocation.objective - bf_obj) <= 1e-9
        assert bf_alloc.feasible


@pytest.mark.gate4
def test_cpsat_status_mapping_unavailable_timeout_and_conservative_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Structural INFEASIBLE when 0 options and allow_defer=False
    inst_inf = AllocationInstance(
        jobs=[_make_job(0)],
        backend_idx=[0],
        options=[[]],
        raw_cost=[[]],
        defer_cost=[1.5],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=False,
        meta={},
    )
    r_inf = solve_cpsat(inst_inf)
    assert r_inf.status == "INFEASIBLE"
    assert r_inf.allocation is None

    # 2. Infeasible capacity with allow_defer=False -> solver INFEASIBLE
    inst_cap_inf = AllocationInstance(
        jobs=[_make_job(0), _make_job(1)],
        backend_idx=[0],
        options=[[_make_opt(0)], [_make_opt(0)]],
        raw_cost=[[0.2], [0.2]],
        defer_cost=[1.5, 1.5],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=False,
        meta={},
    )
    assert solve_cpsat(inst_cap_inf).status == "INFEASIBLE"

    # 3. D-5 conservative 1e6 global_budget rounding never relaxes unscaled float budget
    inst_tight_budget = AllocationInstance(
        jobs=[_make_job(0), _make_job(1)],
        backend_idx=[0, 1],
        options=[[_make_opt(0, client_cost=0.3000004)], [_make_opt(1, client_cost=0.7000004)]],
        raw_cost=[[0.1], [0.1]],
        defer_cost=[1.5, 1.5],
        capacity=np.array([1, 1], dtype=np.int64),
        demand=np.array([1, 1], dtype=np.int64),
        global_budget=1.0,  # unscaled both cost 1.0000008 > 1.0 -> must defer at least one
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    r_b = solve_cpsat(inst_tight_budget)
    assert r_b.status == "OPTIMAL" and r_b.allocation is not None
    assert r_b.allocation.feasible
    assert DEFER in r_b.allocation.assign

    # 4. Status mapping FEASIBLE, TIMEOUT (UNKNOWN), and internal error via mock solver
    from ortools.sat.python import cp_model as real_cp_model

    class _FakeSolverFeasible:
        def __init__(self, target_status: int) -> None:
            self.parameters = real_cp_model.CpSolver().parameters
            self._status = target_status

        def Solve(self, model: Any) -> int:
            _ = model
            return self._status

        def Value(self, var: Any) -> int:
            return 1 if "defer" in var.Name() else 0

    for target, expected in (
        (real_cp_model.FEASIBLE, "FEASIBLE"),
        (real_cp_model.UNKNOWN, "TIMEOUT"),
        (real_cp_model.MODEL_INVALID, "ERROR"),
    ):
        fake_mod = type("FakeCpMod", (), {
            "CpModel": real_cp_model.CpModel,
            "CpSolver": lambda t=target: _FakeSolverFeasible(t),
            "OPTIMAL": real_cp_model.OPTIMAL,
            "FEASIBLE": real_cp_model.FEASIBLE,
            "INFEASIBLE": real_cp_model.INFEASIBLE,
            "UNKNOWN": real_cp_model.UNKNOWN,
        })
        monkeypatch.setattr("qrapid.solvers.cpsat._import_cp_model", lambda fm=fake_mod: (fm, "fake"))
        res_m = solve_cpsat(inst_tight_budget, time_limit_s=1e-4)
        assert res_m.status == expected

    # 5. D-8 OR-Tools ImportError -> SolveResult(status="ERROR") with diagnostic tag
    def _raise_import_err() -> tuple[Any, str]:
        raise ImportError("simulated missing ortools")

    monkeypatch.setattr("qrapid.solvers.cpsat._import_cp_model", _raise_import_err)
    r_imp = solve_cpsat(inst_tight_budget)
    assert r_imp.status == "ERROR"
    assert r_imp.allocation is None
    assert "unavailable" in r_imp.solver

    # 6. Numeric validation & overflow rejection
    bad_inst = AllocationInstance(
        jobs=[_make_job(0)],
        backend_idx=[0],
        options=[[_make_opt(0)]],
        raw_cost=[[1e16]],  # exceeds safe integer scaling limit
        defer_cost=[1.5],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    with pytest.raises(ContractError):
        solve_cpsat(bad_inst)


@pytest.mark.gate4
def test_heuristics_greedy_local_search_random_and_brute_force() -> None:
    rng = make_rng(402)

    # 1. greedy is ALWAYS feasible when allow_defer=True (100 random instances incl. global_budget)
    for k in range(100):
        inst = _random_feasible_instance(rng, allow_defer=True, with_budget=(k % 2 == 0), max_qubits=14)
        for order in ("fcfs", "edf", "priority"):
            g = greedy(inst, order=order)  # type: ignore[arg-type]
            assert g.feasible, f"greedy infeasible for order={order}, k={k}"

    # 2. D-6: greedy compares cheapest feasible option vs defer_cost, including exact tie-break
    for opt_cost, d_cost, expected in (
        (1.8, 1.2, DEFER),  # defer cheaper -> DEFER
        (1.5, 1.5, 0),      # exact tie -> deterministic execution of cheapest option
        (0.4, 1.5, 0),      # option cheaper -> option 0
    ):
        inst_tie = AllocationInstance(
            jobs=[_make_job(0)],
            backend_idx=[0, 1],
            options=[[_make_opt(0), _make_opt(1)]],
            raw_cost=[[opt_cost, opt_cost]],  # equal options -> option 0 tie-break
            defer_cost=[d_cost],
            capacity=np.array([1, 1], dtype=np.int64),
            demand=np.array([1], dtype=np.int64),
            global_budget=None,
            now_tick=0,
            allow_defer=True,
            meta={},
        )
        g_tie = greedy(inst_tie)
        assert g_tie.feasible
        assert g_tie.assign == [expected]

    # 3. local_search never worse than feasible starting point across 200 seeds/instances
    for s_idx in range(200):
        inst = _random_feasible_instance(rng, allow_defer=True, with_budget=(s_idx % 3 == 0), max_qubits=14)
        start = random_sampling(inst, 5, rng) if s_idx % 2 == 0 else greedy(inst)
        ls = local_search(inst, start, make_rng(s_idx))
        assert ls.feasible
        assert ls.objective <= start.objective + 1e-12

    # Pair-swap escape check: single-job moves cannot help, 2-job swap escapes local minimum
    inst_swap = AllocationInstance(
        jobs=[_make_job(0), _make_job(1)],
        backend_idx=[0, 1],
        options=[[_make_opt(0), _make_opt(1)], [_make_opt(0), _make_opt(1)]],
        raw_cost=[[0.9, 0.1], [0.1, 0.9]],
        defer_cost=[2.0, 2.0],
        capacity=np.array([1, 1], dtype=np.int64),
        demand=np.array([1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=False,
        meta={},
    )
    suboptimal = Allocation(assign=[0, 1], feasible=True, objective=1.8)
    improved = local_search(inst_swap, suboptimal, make_rng(99))
    assert improved.feasible and improved.assign == [1, 0] and abs(improved.objective - 0.2) < 1e-12

    # 4. random_sampling fallback to DEFER-all when n_samples=0 or infeasible draws
    r_zero = random_sampling(inst_swap, 0, make_rng(0))
    assert len(r_zero.assign) == 2
    r_defer = random_sampling(_random_feasible_instance(rng, allow_defer=True), 0, make_rng(1))
    assert r_defer.feasible and all(a == DEFER for a in r_defer.assign)

    # 5. brute_force rejects n > QUBIT_CAP_HARD (14) and infeasible QUBO
    builder_16 = QuboBuilder(PenaltyConfig(), qubit_cap=20)
    big_inst = AllocationInstance(
        jobs=[_make_job(i) for i in range(4)],
        backend_idx=[0, 1, 2],
        options=[[_make_opt(0), _make_opt(1), _make_opt(2)] for _ in range(4)],
        raw_cost=[[0.2, 0.3, 0.4] for _ in range(4)],
        defer_cost=[1.5] * 4,
        capacity=np.array([1, 1, 1], dtype=np.int64),
        demand=np.array([1, 1, 1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_big = builder_16.build(big_inst)
    assert qp_big.n > QUBIT_CAP_HARD
    with pytest.raises(QubitBudgetExceeded):
        brute_force(qp_big)


@pytest.mark.gate4
def test_fallback_classical_branches_timeout_defer_all_and_infeasible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    inst = _random_feasible_instance(make_rng(77), allow_defer=True, max_qubits=12)

    # 1. Normal classical route -> PPO_CLASSICAL_ONLY
    sol_cls = solve_round(inst, "classical", 1, cfg, controller=None, rng=make_rng(1), benchmark_oracle=True)
    assert sol_cls.solver_used == "cpsat"
    assert sol_cls.fallback_reason == FallbackReason.PPO_CLASSICAL_ONLY.value
    assert sol_cls.n_qubits == 0
    assert sol_cls.allocation.feasible
    assert sol_cls.oracle_objective is not None
    assert abs(sol_cls.allocation.objective - sol_cls.oracle_objective) <= 1e-9

    # 2. QUBIT_CAP fallback when quantum_first exceeds qubit_cap_hard
    cfg_small_cap = cfg.model_copy(update={"qubit_cap_hard": 2})
    sol_qcap = solve_round(inst, "quantum_first", 1, cfg_small_cap, controller=None, rng=make_rng(2))
    assert sol_qcap.solver_used == "cpsat"
    assert sol_qcap.fallback_reason == FallbackReason.QUBIT_CAP.value
    assert sol_qcap.n_qubits > 2

    # 3. Forced timeout (time_limit_s = 1e-4) takes the greedy path cleanly
    cfg_to = cfg.model_copy(update={"cpsat_time_limit_s": 1e-4})
    # Force CP-SAT to return TIMEOUT deterministically regardless of CPU speed
    monkeypatch.setattr(
        "qrapid.solvers.fallback.solve_cpsat",
        lambda *a, **kw: SolveResult(allocation=None, objective=None, status="TIMEOUT", wall_time_s=1e-4, solver="mock"),
    )
    sol_to = solve_round(inst, "classical", 1, cfg_to, controller=None, rng=make_rng(3))
    assert sol_to.solver_used == "greedy"
    assert sol_to.fallback_reason == FallbackReason.CPSAT_FAILED_GREEDY.value
    assert sol_to.allocation.feasible

    # Verify real 1e-4 timeout call also succeeds deterministically end-to-end without error
    monkeypatch.undo()
    sol_real_tiny = solve_round(inst, "classical", 1, cfg_to, controller=None, rng=make_rng(3))
    assert sol_real_tiny.allocation.feasible
    assert sol_real_tiny.solver_used in ("cpsat", "greedy")

    # 4. defer_all path when CP-SAT fails AND greedy returns infeasible
    monkeypatch.setattr(
        "qrapid.solvers.fallback.solve_cpsat",
        lambda *a, **kw: SolveResult(allocation=None, objective=None, status="ERROR", wall_time_s=0.0, solver="mock"),
    )
    monkeypatch.setattr(
        "qrapid.solvers.fallback.greedy",
        lambda *a, **kw: Allocation(assign=[0] * len(inst.jobs), feasible=False, objective=float("inf")),
    )
    sol_def = solve_round(inst, "classical", 1, cfg, controller=None, rng=make_rng(4))
    assert sol_def.solver_used == "defer_all"
    assert sol_def.fallback_reason == FallbackReason.CPSAT_FAILED_GREEDY.value
    assert sol_def.allocation.feasible
    assert all(x == DEFER for x in sol_def.allocation.assign)

    # 5. allow_defer=False when CP-SAT & greedy both fail -> InfeasibleInstance
    inst_no_def = _random_feasible_instance(make_rng(88), allow_defer=False, max_qubits=12)
    monkeypatch.setattr(
        "qrapid.solvers.fallback.greedy",
        lambda *a, **kw: Allocation(assign=[0] * len(inst_no_def.jobs), feasible=False, objective=float("inf")),
    )
    with pytest.raises(InfeasibleInstance):
        solve_round(inst_no_def, "classical", 1, cfg, controller=None, rng=make_rng(5))

    # 6. Phase 5 live quantum_first executes within qubit_cap_hard; Phase 7 surrogate remains unimplemented (CC-007)
    monkeypatch.undo()
    sol_q = solve_round(inst, "quantum_first", 1, cfg, controller=None, rng=make_rng(6))
    assert sol_q.allocation.feasible
    assert sol_q.solver_used in ("vqe", "cpsat", "greedy", "defer_all")
    with pytest.raises(NotImplementedError):
        solve_round(inst, "classical", 1, cfg, controller=None, rng=make_rng(6), mode="surrogate")


@pytest.mark.gate4
def test_cpsat_full_queue_vs_window_dominance_property() -> None:
    """Prove & verify D-9 queue-level dominance over 60 generated random queues."""
    cat = load_catalog(REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")
    weights, tau_fid = load_objective_preset("balanced")
    from qrapid.core.types import ChanceConfig

    chance = ChanceConfig(enabled=True, tau_late=0.25, tau_fid=tau_fid, tau_budget=0.25)
    rng = make_rng(909)
    saw_skipped_queue = False

    for q_idx in range(60):
        models = [BackendModel(spec, make_rng(1000 + q_idx * 10 + b)) for b, spec in enumerate(cat)]
        states = [m.state for m in models]
        n_q = int(rng.integers(3, 12))
        queue = [
            _make_job(
                i,
                arrival_tick=0,
                deadline_tick=int(rng.integers(15, 60)),
                budget=float(rng.uniform(40.0, 150.0)),
                n_qubits=int(rng.integers(2, 11)),
            )
            for i in range(n_q)
        ]

        inst_win, outside_win = build_instance(
            queue,
            states,
            now=0,
            weights=weights,
            policy="fcfs",
            qubit_cap=int(rng.choice([8, 10, 12, 14])),
            allow_defer=True,
            chance=chance,
            max_eligible=MAX_ELIGIBLE_PER_JOB,
            max_window=4,
        )
        inst_full, outside_full = build_instance(
            queue,
            states,
            now=0,
            weights=weights,
            policy="fcfs",
            qubit_cap=10**9,
            allow_defer=True,
            chance=chance,
            max_eligible=MAX_ELIGIBLE_PER_JOB,
            max_window=16,
        )
        if inst_win is None or inst_full is None:
            continue

        # Only compare over eligible jobs covered by full queue (any job with 0 eligible options stays out of both)
        sol_w = solve_cpsat(inst_win, num_workers=1, seed=q_idx)
        sol_f = solve_cpsat(inst_full, num_workers=1, seed=q_idx)
        assert sol_w.status == "OPTIMAL" and sol_f.status == "OPTIMAL"
        assert sol_w.objective is not None and sol_f.objective is not None

        outside_eligible_ids = {j.job_id for j in inst_full.jobs} - {j.job_id for j in inst_win.jobs}
        defer_pad = sum(compute_defer_cost(j, 0) for j in outside_win if j.job_id in outside_eligible_ids)
        queue_obj_win = sol_w.objective + defer_pad
        assert sol_f.objective <= queue_obj_win + 1e-9

        if outside_eligible_ids:
            saw_skipped_queue = True
        else:
            assert abs(sol_f.objective - sol_w.objective) <= 1e-9

    assert saw_skipped_queue, "Property test must exercise queues where window skips eligible jobs"


@pytest.mark.gate4
def test_stats_bootstrap_wilcoxon_holm_jain_brier_and_pareto_hypervolume() -> None:
    # 1. Bootstrap 95% CI coverage >= 93% over 500 simulated experiments
    rng_exp = make_rng(2026)
    true_mean = 2.5
    covered = 0
    for s in range(500):
        sample = rng_exp.normal(loc=true_mean, scale=1.2, size=50)
        _, lo, hi = bootstrap_ci(sample, stat=np.mean, n_boot=500, alpha=0.05, seed=s)
        if lo <= true_mean <= hi:
            covered += 1
    assert covered / 500.0 >= 0.93

    # 2. paired_wilcoxon parity + D-7 all-zero edge case
    a = np.array([1.2, 2.3, 3.1, 4.0, 2.8, 5.5, 3.9, 4.4])
    b = np.array([1.0, 2.0, 3.1, 3.5, 2.9, 4.9, 3.7, 4.0])
    stat_w, p_w = paired_wilcoxon(a, b)
    sp_res = scipy_stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    assert abs(stat_w - float(sp_res.statistic)) < 1e-12
    assert abs(p_w - float(sp_res.pvalue)) < 1e-12
    assert paired_wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == (0.0, 1.0)

    # 3. cliffs_delta_paired, hodges_lehmann_shift, cohens_dz
    assert cliffs_delta_paired([3.0, 2.0, 1.0, 5.0], [1.0, 2.0, 2.0, 4.0]) == pytest.approx(0.25)
    assert hodges_lehmann_shift([2.0, 4.0, 6.0], [1.0, 2.0, 3.0]) == pytest.approx(2.0)
    d = np.array([1.0, 2.0, 3.0, 4.0])
    assert abs(cohens_dz(d + 1.0, np.ones(4)) - float(np.mean(d) / np.std(d, ddof=1))) < 1e-12

    # 4. Holm-Bonferroni hand example
    pvals = {"h1": 0.008, "h2": 0.015, "h3": 0.024, "h4": 0.030, "h5": 0.400}
    adj = holm_bonferroni(pvals, alpha=0.05)
    # Ranks: 0.008*5=0.04 (rej), 0.015*4=0.06 (not rej), 0.024*3=0.072, 0.030*2=0.06->0.072, 0.400*1=0.400
    assert abs(adj["h1"][0] - 0.04) < 1e-12 and adj["h1"][1] is True
    assert abs(adj["h2"][0] - 0.06) < 1e-12 and adj["h2"][1] is False
    assert abs(adj["h3"][0] - 0.072) < 1e-12 and adj["h3"][1] is False
    assert abs(adj["h4"][0] - 0.072) < 1e-12 and adj["h4"][1] is False
    assert abs(adj["h5"][0] - 0.400) < 1e-12 and adj["h5"][1] is False

    # 5. Jain index + Brier + reliability_curve
    assert jain_fairness([5.0, 5.0, 5.0, 5.0]) == pytest.approx(1.0)
    assert jain_fairness([1.0, 0.0, 0.0, 0.0]) == pytest.approx(0.25)
    assert jain_fairness([0.0, 0.0, 0.0]) == pytest.approx(1.0)
    with pytest.raises(ContractError):
        jain_fairness([-1.0, 2.0])

    assert brier([0.2, 0.8], [0, 1]) == pytest.approx(0.04)
    rc = reliability_curve([0.1, 0.15, 0.85, 0.9], [0, 0, 1, 1], bins=5)
    assert rc["counts"].sum() == 4
    assert rc["ece"] >= 0.0

    # 6. Pareto & Hypervolume exact verification against brute-force grid union (d in {2..5})
    rng_hv = make_rng(515)
    for d in (2, 3, 4, 5):
        ref = np.full(d, 1.5, dtype=np.float64)
        for trial in range(15):
            pts = rng_hv.uniform(0.0, 1.7, size=(6 if d == 5 else 10, d))
            front = pareto_front(pts)
            # No point in front dominates another
            for i in range(len(front)):
                for j in range(len(front)):
                    if i != j:
                        assert not (np.all(front[i] <= front[j]) and np.any(front[i] < front[j]))
            hv_val = hypervolume(pts, ref)
            hv_bf = _bruteforce_hv_grid(pts, ref)
            assert abs(hv_val - hv_bf) <= 1e-9, f"d={d}, trial={trial}: {hv_val} vs {hv_bf}"

    with pytest.raises(ContractError):
        hypervolume(np.zeros((2, 6)), np.ones(6))


@pytest.mark.gate4
def test_reward_calibration_hygiene_and_phase4_import_isolation(tmp_path: Path) -> None:
    # D-3 calibration validation
    sp, es, tr = load_reward_scales(calibration_path=REPO_ROOT / "calibration.json")
    assert sp > 0.0 and es > 0.0 and tr > 0.0
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ContractError):
            load_reward_scales(profit_scale_s_p=bad, e_scale=es, t_ref=tr)  # type: ignore[arg-type]

    bad_cal = tmp_path / "bad_cal.json"
    bad_cal.write_text(json.dumps({"simulator_calibration": {"E_scale": 10.0}}), encoding="utf-8")
    with pytest.raises(ContractError):
        load_reward_scales(calibration_path=bad_cal)

    rcfg = RewardConfig(w_c=1.0, w_l=0.5, w_s=2.0, w_q=0.3, w_p=1.0, w_u=0.3, w_e=0.1, w_o=0.3, lam=0.5)
    sm = TickSummary(
        tick=0,
        n_arrived=2,
        n_completed=1,
        n_expired=1,
        n_deferred=0,
        n_viol_late=0,
        n_viol_fid=0,
        n_viol_budget=0,
        n_viol_expired=1,
        revenue=20.0,
        op_cost=5.0,
        prov_cost=3.0,
        refund=0.0,
        profit=12.0,
        client_cost_net_sum=0.5,
        latency_norm_sum=0.4,
        quality_loss_sum=0.1,
        energy_sum=10.0,
        busy_slot_ticks=1.0,
        prov_slot_ticks=2.0,
        sla_pred_sum=0.95,
        sla_real_sum=1.0,
        brier_terms=[(0.05, 0)],
        opt_latency_ticks=0.0,
    )
    # Verify exact n_completed vs n_resolved denominators: c_net=0.5/1, V_t=1/(1+1)=0.5
    r_val = compute_joint_reward_tick(sm, rcfg, s_p=sp, e_scale=es, t_ref=tr)
    expected_rc = -(1.0 * 0.5 + 0.5 * 0.4 + 2.0 * 0.5 + 0.3 * 0.1)
    expected_rp = 1.0 * (12.0 / sp) + 0.3 * 0.5 - 0.1 * (10.0 / es)
    expected_r = 0.5 * expected_rp + 0.5 * expected_rc
    assert abs(r_val - expected_r) < 1e-12

    # Hygiene enforcement (§17.5)
    with pytest.raises(ContractError):
        verify_rows_hygiene([{"solver_mode": "surrogate", "privileged_reward": 0, "observation_mode": "shot_estimated"}])
    with pytest.raises(ContractError):
        verify_rows_hygiene([{"solver_mode": "real", "privileged_reward": 1, "observation_mode": "shot_estimated"}])
    with pytest.raises(ContractError):
        verify_rows_hygiene([{"solver_mode": "real", "privileged_reward": 0, "observation_mode": "exact_sim"}])

    # Cross-cutting import isolation: Phases 6-12 remain forbidden everywhere; Phase 5 quantum solver modules
    # remain forbidden outside solvers/fallback.py (CC-007 activates quantum_first in fallback.py for Phase 5).
    phase6_plus_forbidden = (
        "qrapid.extensions",
        "qrapid.surrogate",
        "qrapid.agents.ddqn",
        "qrapid.raqo",
    )
    phase5_quantum_mods = (
        "qrapid.quantum.vqe",
        "qrapid.quantum.qaoa",
        "qrapid.quantum.engines",
    )
    for pkg in ("core", "envs", "allocation", "solvers", "metrics", "baselines"):
        for py_file in (REPO_ROOT / "src" / "qrapid" / pkg).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                else:
                    continue
                for mod_name in names:
                    for forb in phase6_plus_forbidden:
                        assert not mod_name.startswith(forb), f"{py_file} imports forbidden {mod_name}"
                    if not (pkg == "solvers" and py_file.name == "fallback.py"):
                        for forb in phase5_quantum_mods:
                            assert not mod_name.startswith(forb), f"{py_file} imports forbidden {mod_name}"

    # Verify EpisodeMetrics exposes all 35 + 10 fields
    assert len(fields(EpisodeMetrics)) == 45


@pytest.mark.gate4
def test_phase4_review_hardening_f4_f5_and_f7() -> None:
    """Verify F-4 cohens_dz edge cases, F-5 np.integer scalar support, and F-7 conservative/quantization bounds."""
    # F-4: cohens_dz on identical pairs (0.0) and constant non-zero shifts (±inf)
    assert cohens_dz([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    pos_inf = cohens_dz([2.0, 2.0, 2.0], [1.0, 1.0, 1.0])
    neg_inf = cohens_dz([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert math.isinf(pos_inf) and pos_inf > 0.0
    assert math.isinf(neg_inf) and neg_inf < 0.0

    # F-5: NumPy integer scalar acceptance vs rejection of bool/float/complex/negative/overflow
    inst_simple = AllocationInstance(
        jobs=[_make_job(0)],
        backend_idx=[0, 1],
        options=[[_make_opt(0), _make_opt(1)]],
        raw_cost=[[0.2, 0.4]],
        defer_cost=[1.5],
        capacity=np.array([1, 1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    res_np = solve_cpsat(inst_simple, num_workers=np.int64(1), seed=np.int32(7))
    assert res_np.status == "OPTIMAL"
    assert local_search(inst_simple, None, make_rng(0), max_iters=np.int64(5)).feasible
    assert random_sampling(inst_simple, np.int64(5), make_rng(0)).feasible
    pt, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=np.int64(50), seed=np.int64(3))
    assert lo <= pt <= hi
    assert reliability_curve([0.1, 0.9], [0, 1], bins=np.int64(5))["counts"].sum() == 2

    for bad_int in (True, False, 1.5, 1 + 2j, -1, 10**400):
        with pytest.raises(ContractError):
            solve_cpsat(inst_simple, num_workers=bad_int)  # type: ignore[arg-type]
        if bad_int != -1:
            with pytest.raises(ContractError):
                solve_cpsat(inst_simple, seed=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ContractError):
            local_search(inst_simple, None, make_rng(0), max_iters=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ContractError):
            bootstrap_ci([1.0, 2.0], n_boot=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ContractError):
            reliability_curve([0.1, 0.9], [0, 1], bins=bad_int)  # type: ignore[arg-type]

    # F-7 (a): Conservative ceil(c * 1e6 - 1e-12) rejects 1/3 + 1/3 + 1/3 <= 1.0 cleanly without relaxing budget
    jobs3 = [_make_job(i) for i in range(3)]
    opts3 = [[_make_opt(i, client_cost=1.0 / 3.0)] for i in range(3)]
    inst_thirds = AllocationInstance(
        jobs=jobs3,
        backend_idx=[0, 1, 2],
        options=opts3,
        raw_cost=[[0.1], [0.1], [0.1]],
        defer_cost=[1.5, 1.5, 1.5],
        capacity=np.array([1, 1, 1], dtype=np.int64),
        demand=np.array([1, 1, 1], dtype=np.int64),
        global_budget=1.0,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    res_t = solve_cpsat(inst_thirds)
    assert res_t.status == "OPTIMAL" and res_t.allocation is not None
    assert res_t.allocation.feasible
    assert res_t.allocation.assign.count(DEFER) == 1
    assert greedy(inst_thirds).assign == [0, 0, 0]

    # F-7 (b): Sub-micro-unit quantization bound <= 0.5 * N * 1e-6 vs exact brute_force
    inst_quant = AllocationInstance(
        jobs=[_make_job(0), _make_job(1)],
        backend_idx=[0, 1],
        options=[[_make_opt(0), _make_opt(1)], [_make_opt(0), _make_opt(1)]],
        raw_cost=[[0.1000001, 0.1000000], [0.2000001, 0.2000000]],
        defer_cost=[1.5, 1.5],
        capacity=np.array([1, 1], dtype=np.int64),
        demand=np.array([1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_q = QuboBuilder(PenaltyConfig(), qubit_cap=QUBIT_CAP_HARD).build(inst_quant)
    _, bf_q_obj = brute_force(qp_q)
    cp_q = solve_cpsat(inst_quant)
    assert cp_q.objective is not None
    assert abs(cp_q.objective - bf_q_obj) <= 0.5 * len(inst_quant.jobs) * 1e-6 + 1e-12
