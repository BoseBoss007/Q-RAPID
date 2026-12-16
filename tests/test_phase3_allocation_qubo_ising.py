"""Phase 3 / Gate 3 test suite: allocation model, QUBO builder, Ising mapping, and §9.3–§9.4 checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ortools.sat.python import cp_model

from qrapid.allocation import (
    build_instance,
    capacity_pairwise_is_exact,
    check_allocation,
    eligible_options,
    feasible_mask_bits,
    plan_capacity_encoding,
    qubit_count,
    raw_cost_matrix,
)
from qrapid.core.config import ObjectiveWeights, PenaltyConfig, load_config
from qrapid.core.constants import MAX_ELIGIBLE_PER_JOB, QUBIT_CAP_HARD
from qrapid.core.errors import ContractError, InfeasibleInstance, QubitBudgetExceeded
from qrapid.core.seeding import make_rng
from qrapid.core.types import DEFER, AllocationInstance, BackendSpec, BackendState, ChanceConfig, Job, OptionEstimate
from qrapid.envs.backends import BackendModel, load_catalog
from qrapid.quantum import (
    QuboBuilder,
    add_squared_linear,
    bits_matrix,
    brute_force_oracle,
    ising_energies,
    pauli_terms,
    qubo_to_ising,
    tune_penalties,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = REPO_ROOT / "tests" / "golden" / "r1_golden_vectors.json"


def _weights_balanced() -> ObjectiveWeights:
    return ObjectiveWeights(alpha=0.25, beta=0.20, gamma=0.05, delta=0.20, epsilon=0.20, eta=0.05, zeta=0.05)


def _dummy_job(
    job_id: int = 0,
    *,
    arrival_tick: int = 0,
    n_qubits: int = 4,
    depth: int = 40,
    shots: int = 2000,
    deadline_tick: int = 20,
    budget: float = 100.0,
    min_fidelity: float = 0.55,
    priority: int = 1,
    classical_ok: bool = True,
) -> Job:
    n_2q = int(round(0.35 * depth * n_qubits / 2.0))
    n_1q = max(0, depth * n_qubits - 2 * n_2q)
    return Job(
        job_id=job_id,
        arrival_tick=arrival_tick,
        n_qubits=n_qubits,
        depth=depth,
        n_1q=n_1q,
        n_2q=n_2q,
        shots=shots,
        deadline_tick=deadline_tick,
        budget=budget,
        min_fidelity=min_fidelity,
        priority=priority,
        classical_ok=classical_ok,
    )


def _dummy_option(
    backend_idx: int,
    *,
    client_cost: float = 10.0,
    energy: float = 25.0,
    est_fidelity: float = 0.9,
    completion_tick: float = 4.0,
    p_viol: float = 0.02,
    provider_profit: float = 4.0,
    free_slots_after: int = 0,
) -> OptionEstimate:
    return OptionEstimate(
        backend_idx=backend_idx,
        exec_ticks=2.0,
        exec_sigma_ticks=0.2,
        wait_ticks=1.0,
        completion_tick=completion_tick,
        completion_sigma=0.25,
        client_cost=client_cost,
        energy=energy,
        est_fidelity=est_fidelity,
        fid_sigma=0.01,
        p_late=0.01,
        p_fid=0.01,
        p_budget=0.0,
        p_viol=p_viol,
        op_cost=client_cost - provider_profit,
        provider_profit=provider_profit,
        free_slots_after=free_slots_after,
    )


def _random_instance(
    rng: np.random.Generator,
    *,
    max_jobs: int = 3,
    max_backends: int = 2,
    max_cap: int = 3,
    max_demand: int = 2,
    allow_defer: bool = True,
    zero_costs: bool = False,
    with_global_budget: bool = False,
) -> AllocationInstance:
    n_jobs = int(rng.integers(1, max_jobs + 1))
    n_b = int(rng.integers(1, max_backends + 1))
    backend_idx = list(range(n_b))
    capacity = rng.integers(1, max_cap + 1, size=n_b, dtype=np.int64)
    demand = rng.integers(1, max_demand + 1, size=n_jobs, dtype=np.int64)
    jobs: list[Job] = []
    options: list[list[OptionEstimate]] = []
    raw_cost: list[list[float]] = []
    defer_cost: list[float] = []

    for i in range(n_jobs):
        jobs.append(_dummy_job(job_id=i))
        mask = rng.random(n_b) < 0.8
        if not mask.any():
            mask[int(rng.integers(0, n_b))] = True
        b_choices = [j for j in range(n_b) if mask[j]][:MAX_ELIGIBLE_PER_JOB]
        opts_i = [
            _dummy_option(j, client_cost=float(rng.uniform(2.0, 20.0)))
            for j in b_choices
        ]
        options.append(opts_i)
        if zero_costs:
            raw_cost.append([0.0] * len(opts_i))
            defer_cost.append(0.0)
        else:
            raw_cost.append([float(rng.uniform(-0.2, 2.0)) for _ in opts_i])
            defer_cost.append(float(rng.uniform(1.0, 2.0)))

    global_budget = float(rng.uniform(5.0, 25.0)) if with_global_budget else None
    return AllocationInstance(
        jobs=jobs,
        backend_idx=backend_idx,
        options=options,
        raw_cost=raw_cost,
        defer_cost=defer_cost,
        capacity=capacity,
        demand=demand,
        global_budget=global_budget,
        now_tick=0,
        allow_defer=allow_defer,
        meta={},
    )


def _naive_reference_qubo(inst: AllocationInstance, kappa_a: float, kappa_b: float) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Deliberately naive scalar-loop QUBO reference (does not share code with QuboBuilder)."""
    n_jobs = len(inst.jobs)
    n_local = len(inst.backend_idx)
    g_to_l = {g: j for j, g in enumerate(inst.backend_idx)}

    # Build variable list manually
    vars_x: list[tuple[int, int, int | None]] = []  # (job, opt, local_backend_or_None)
    groups: list[list[int]] = []
    raw_all: list[float] = []
    cost_offset = 0.0
    for i in range(n_jobs):
        g: list[int] = []
        g_raw: list[float] = []
        for o_idx, opt in enumerate(inst.options[i]):
            idx = len(vars_x)
            vars_x.append((i, o_idx, g_to_l[int(opt.backend_idx)]))
            g.append(idx)
            g_raw.append(float(inst.raw_cost[i][o_idx]))
        if inst.allow_defer:
            idx = len(vars_x)
            vars_x.append((i, DEFER, None))
            g.append(idx)
            g_raw.append(float(inst.defer_cost[i]))
        m = min(g_raw)
        cost_offset += m
        raw_all.extend(v - m for v in g_raw)
        groups.append(g)

    enc = plan_capacity_encoding(inst.options, inst.capacity, inst.demand, backend_idx=inst.backend_idx)
    slack_entries: list[tuple[int, int, int]] = []  # (var_idx, local_j, weight)
    idx_counter = len(vars_x)
    for j in range(n_local):
        if enc[j] == "slack":
            l_j = math.ceil(math.log2(int(inst.capacity[j]) + 1))
            for b in range(l_j):
                slack_entries.append((idx_counter, j, 1 << b))
                raw_all.append(0.0)
                idx_counter += 1

    n = idx_counter
    cost_vec = np.array(raw_all, dtype=np.float64)
    rmax = max(raw_all) if raw_all else 0.0
    c_max = 1.0 if rmax < 1e-6 else rmax
    A = kappa_a * c_max
    B = kappa_b * c_max

    Q_ref = np.zeros((n, n), dtype=np.float64)
    offset_ref = 0.0

    # Economic
    for k in range(n):
        Q_ref[k, k] += cost_vec[k]

    # One-hot via naive term expansion of A * (1 - sum x)^2
    for g in groups:
        offset_ref += A
        for k in g:
            Q_ref[k, k] += -2.0 * A + A  # -2A linear + A*x^2
        for a_i in range(len(g)):
            for b_i in range(a_i + 1, len(g)):
                u, v = min(g[a_i], g[b_i]), max(g[a_i], g[b_i])
                Q_ref[u, v] += 2.0 * A

    # Capacity
    for j in range(n_local):
        cap_j = int(inst.capacity[j])
        x_on_j = [(k, int(inst.demand[job_i])) for k, (job_i, _o, lj) in enumerate(vars_x) if lj == j]
        if enc[j] == "none":
            continue
        if enc[j] == "pairwise":
            for a_i in range(len(x_on_j)):
                k1, q1 = x_on_j[a_i]
                for b_i in range(a_i + 1, len(x_on_j)):
                    k2, q2 = x_on_j[b_i]
                    if q1 + q2 > cap_j:
                        Q_ref[min(k1, k2), max(k1, k2)] += B
        else:
            terms = list(x_on_j) + [(ks, ws) for ks, lj, ws in slack_entries if lj == j]
            offset_ref += B * (cap_j ** 2)
            for k, wk in terms:
                Q_ref[k, k] += B * (wk ** 2 - 2.0 * cap_j * wk)
            for a_i in range(len(terms)):
                k1, w1 = terms[a_i]
                for b_i in range(a_i + 1, len(terms)):
                    k2, w2 = terms[b_i]
                    Q_ref[min(k1, k2), max(k1, k2)] += 2.0 * B * w1 * w2

    return Q_ref, float(offset_ref), cost_vec, float(cost_offset)


def _subset_pairwise_exact_bruteforce(demands: list[int], cap: int) -> bool:
    """Independent reference subset checker for pairwise exactness."""
    m = len(demands)
    if sum(demands) <= cap:
        return True
    for s_mask in range(1, 1 << m):
        chosen = [demands[idx] for idx in range(m) if (s_mask >> idx) & 1]
        if sum(chosen) > cap:
            pair_viol = any(chosen[a] + chosen[b] > cap for a in range(len(chosen)) for b in range(a + 1, len(chosen)))
            if not pair_viol:
                return False
    return True


def _cpsat_reference_solve(inst: AllocationInstance) -> float | None:
    """Independent test-local OR-Tools CP-SAT reference solver (keeps solvers/cpsat.py untouched)."""
    model = cp_model.CpModel()
    g_to_l = {g: j for j, g in enumerate(inst.backend_idx)}
    scale = 1_000_000

    x_vars: dict[tuple[int, int], cp_model.IntVar] = {}
    obj_terms: list[Any] = []
    backend_loads: list[list[Any]] = [[] for _ in range(len(inst.backend_idx))]
    budget_terms: list[Any] = []

    for i in range(len(inst.jobs)):
        row_vars: list[cp_model.IntVar] = []
        for o_idx, opt in enumerate(inst.options[i]):
            v = model.NewBoolVar(f"x_{i}_{o_idx}")
            x_vars[(i, o_idx)] = v
            row_vars.append(v)
            obj_terms.append(int(round(float(inst.raw_cost[i][o_idx]) * scale)) * v)
            backend_loads[g_to_l[int(opt.backend_idx)]].append(int(inst.demand[i]) * v)
            if inst.global_budget is not None:
                budget_terms.append(int(round(float(opt.client_cost) * 1000)) * v)
        if inst.allow_defer:
            vd = model.NewBoolVar(f"x_{i}_defer")
            x_vars[(i, DEFER)] = vd
            row_vars.append(vd)
            obj_terms.append(int(round(float(inst.defer_cost[i]) * scale)) * vd)
        if not row_vars:
            return None
        model.Add(sum(row_vars) == 1)

    for j, loads in enumerate(backend_loads):
        if loads:
            model.Add(sum(loads) <= int(inst.capacity[j]))

    if inst.global_budget is not None and budget_terms:
        model.Add(sum(budget_terms) <= int(math.floor(float(inst.global_budget) * 1000 + 1e-6)))

    model.Minimize(sum(obj_terms))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    total = 0.0
    for (i, o_idx), v in x_vars.items():
        if solver.Value(v) == 1:
            total += float(inst.defer_cost[i] if o_idx == DEFER else inst.raw_cost[i][o_idx])
    return total


# ---------------------------------------------------------------------------
# 1. Costs, E_ref policy, and eligibility unit checks
# ---------------------------------------------------------------------------


@pytest.mark.gate3
def test_costs_signed_profit_no_vhat_defer_floor_and_e_ref_policy(tmp_path: Path) -> None:
    weights = _weights_balanced()
    job = _dummy_job(job_id=0, arrival_tick=2, deadline_tick=12, budget=50.0, priority=2)
    opt_neg = _dummy_option(0, client_cost=10.0, energy=25.0, est_fidelity=0.88, completion_tick=6.0, p_viol=0.05, provider_profit=-5.0, free_slots_after=1)
    opt_zero = _dummy_option(0, client_cost=10.0, energy=25.0, est_fidelity=0.88, completion_tick=6.0, p_viol=0.05, provider_profit=0.0, free_slots_after=1)

    raw_costs, defer_costs = raw_cost_matrix(
        [[opt_neg, opt_zero]],
        weights,
        now=5,
        defer_inputs={"jobs": [job], "slots_by_backend": {0: 3}, "E_ref": 50.0},
    )
    # Signed profit P̂ < 0 increases cost vs P̂ = 0: diff = -η * (-0.5) - (-η * 0) = +0.025
    assert raw_costs[0][0] > raw_costs[0][1]
    assert abs((raw_costs[0][0] - raw_costs[0][1]) - 0.025) < 1e-12
    # Exact hand check of §5.3 on opt_zero (slots=3, free_after=1 => Û=2/3)
    expected_zero = (
        0.25 * (10.0 / 50.0)
        + 0.20 * ((6.0 - 5.0) / 7.0)
        + 0.05 * (25.0 / 50.0)
        + 0.20 * (1.0 - 0.88)
        + 0.20 * 0.05
        - 0.05 * 0.0
        - 0.05 * (2.0 / 3.0)
    )
    assert abs(raw_costs[0][1] - expected_zero) < 1e-12
    assert defer_costs[0] >= 1.0
    assert abs(defer_costs[0] - (1.0 + 0.25 + 0.5 * 0.3)) < 1e-12

    # Omitted / None override loads calibration.json
    cal_data = json.loads((REPO_ROOT / "calibration.json").read_text(encoding="utf-8"))
    cal_e_ref = float(cal_data["simulator_calibration"]["E_ref"])
    rc_default, _ = raw_cost_matrix([[opt_zero]], weights, now=5, defer_inputs={"jobs": [job], "slots_by_backend": {0: 3}})
    rc_explicit, _ = raw_cost_matrix([[opt_zero]], weights, now=5, defer_inputs={"jobs": [job], "slots_by_backend": {0: 3}, "E_ref": cal_e_ref})
    assert abs(rc_default[0][0] - rc_explicit[0][0]) < 1e-12

    # Missing calibration or invalid E_ref values fail fast with ContractError
    missing_cal = tmp_path / "missing_calibration.json"
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt_zero]], weights, now=5, defer_inputs={"jobs": [job], "calibration_path": missing_cal})

    for bad_val in (0.0, -5.0, float("nan"), float("inf"), float("-inf"), True, False, "58.5"):
        with pytest.raises(ContractError):
            raw_cost_matrix([[opt_zero]], weights, now=5, defer_inputs={"jobs": [job], "E_ref": bad_val})


@pytest.mark.gate3
def test_eligible_options_filtering_sorting_and_pruning() -> None:
    catalog = load_catalog(REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")
    rng = make_rng(7)
    states = []
    for spec in catalog:
        m = BackendModel(spec, rng)
        m.state.provisioned = True
        states.append(m.state)

    # Job with classical_ok=True and moderate depth/shots fits all 4 backends -> pruned to 3 sorted by raw_cost
    job = _dummy_job(job_id=0, n_qubits=4, depth=25, shots=2000, deadline_tick=40, budget=250.0, min_fidelity=0.50, classical_ok=True)
    opts = eligible_options(job, states, now=0, opt_latency_s=0.0, weights=_weights_balanced(), chance=ChanceConfig())
    assert len(opts) == MAX_ELIGIBLE_PER_JOB == 3

    raw_c, _ = raw_cost_matrix([opts], _weights_balanced(), now=0, defer_inputs={"jobs": [job], "backends": states})
    assert raw_c[0] == sorted(raw_c[0])

    # Unprovisioned or unavailable blocks eligibility, and overly impossible fidelity returns []
    for st in states:
        st.provisioned = False
    assert eligible_options(job, states, now=0, opt_latency_s=0.0, weights=_weights_balanced(), chance=ChanceConfig()) == []


# ---------------------------------------------------------------------------
# 2. Golden Vectors G-A..G-D against Production QuboBuilder / Ising (§9.3)
# ---------------------------------------------------------------------------


@pytest.mark.gate3
def test_production_golden_vectors_ga_gb_gc_gd_and_q5_counterexample() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    cfg = PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="auto")
    builder = QuboBuilder(cfg, qubit_cap=QUBIT_CAP_HARD)

    # G-A: assignment term
    ga = golden["G-A"]
    inst_ga = AllocationInstance(
        jobs=[_dummy_job(0)],
        backend_idx=[0, 1],
        options=[[_dummy_option(0), _dummy_option(1)]],
        raw_cost=[ga["shifted_costs"][:2]],
        defer_cost=[ga["shifted_costs"][2]],
        capacity=np.array([2, 2], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_ga = builder.build(inst_ga)
    assert abs(qp_ga.penalties["A"] - ga["A"]) < 1e-12
    assert abs(qp_ga.offset - ga["offset"]) < 1e-12
    assert np.max(np.abs(qp_ga.Q - np.array(ga["Q"], dtype=np.float64))) < 1e-12
    e_ga = qp_ga.energies()
    for bits_str, expected_e in ga["expected_energies"].items():
        b_idx = int(bits_str, 2)
        assert abs(float(e_ga[b_idx]) - float(expected_e)) < 1e-12

    # G-B: pairwise capacity with two symmetric feasible minimisers
    gb = golden["G-B"]
    inst_gb = AllocationInstance(
        jobs=[_dummy_job(0), _dummy_job(1)],
        backend_idx=[0],
        options=[[_dummy_option(0)], [_dummy_option(0)]],
        raw_cost=[[gb["shifted_costs"][0]], [gb["shifted_costs"][2]]],
        defer_cost=[gb["shifted_costs"][1], gb["shifted_costs"][3]],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_gb = builder.build(inst_gb)
    assert qp_gb.penalties["capacity_mode_by_backend"][0] == "pairwise"
    assert np.max(np.abs(qp_gb.Q - np.array(gb["Q"], dtype=np.float64))) < 1e-12
    assert abs(qp_gb.offset - float(gb["offset"])) < 1e-12
    e_gb = qp_gb.energies()
    feas_gb = qp_gb.feasible_mask()
    min_gb = float(np.min(e_gb))
    assert abs(min_gb - float(gb["min_energy"])) < 1e-12
    min_bitstrs = [format(idx, "04b") for idx in np.where(np.abs(e_gb - min_gb) < 1e-12)[0]]
    assert set(min_bitstrs) == set(gb["minimisers"])
    assert all(bool(feas_gb[int(bs, 2)]) for bs in min_bitstrs)
    for bits_str, expected_e in gb["expected_energies"].items():
        assert abs(float(e_gb[int(bits_str, 2)]) - float(expected_e)) < 1e-12

    # G-C: Ising conversion on raw Q=[[1,2],[0,-1]], offset=0.5 via QuboProblem container
    gc = golden["G-C"]
    dummy_inst = AllocationInstance(
        jobs=[_dummy_job(0)],
        backend_idx=[0],
        options=[[_dummy_option(0)]],
        raw_cost=[[0.0]],
        defer_cost=[1.0],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_gc = builder.build(dummy_inst)
    qp_gc.Q = np.array(gc["Q"], dtype=np.float64)
    qp_gc.offset = float(gc["offset_qubo"])
    qp_gc._energies_cache = None
    ip_gc = qubo_to_ising(qp_gc)
    assert np.max(np.abs(ip_gc.h - np.array(gc["h"], dtype=np.float64))) < 1e-12
    assert np.max(np.abs(ip_gc.J - np.array(gc["J"], dtype=np.float64))) < 1e-12
    assert abs(ip_gc.offset - float(gc["offset_ising"])) < 1e-12
    e_gc = ising_energies(ip_gc)
    for bits_str, expected_e in gc["expected_energies"].items():
        assert abs(float(e_gc[int(bits_str, 2)]) - float(expected_e)) < 1e-12
    assert np.max(np.abs(e_gc - qp_gc.energies())) < 1e-12
    coeffs_gc, wires_gc = pauli_terms(ip_gc)
    assert len(coeffs_gc) == len(wires_gc)

    # G-D: slack capacity Q_j=3, 4 unit jobs + DEFER + 2 slack bits (n=10, 1024 states)
    gd = golden["G-D"]
    inst_gd = AllocationInstance(
        jobs=[_dummy_job(i) for i in range(4)],
        backend_idx=[0],
        options=[[_dummy_option(0)] for _ in range(4)],
        raw_cost=[[gd["shifted_costs"][2 * i]] for i in range(4)],
        defer_cost=[gd["shifted_costs"][2 * i + 1] for i in range(4)],
        capacity=np.array([gd["Q_j"]], dtype=np.int64),
        demand=np.array(gd["demands"], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    assert not capacity_pairwise_is_exact(inst_gd.options, inst_gd.capacity, inst_gd.demand)
    qp_gd = builder.build(inst_gd)
    assert qp_gd.n == gd["n"] == 10
    assert qp_gd.penalties["capacity_mode_by_backend"][0] == "slack"
    feas_gd = qp_gd.feasible_mask()
    cons_gd = qp_gd.consistent_mask()
    assert int(np.sum(feas_gd)) == gd["expected_feasible_states"] == 60
    assert int(np.sum(cons_gd)) == gd["expected_consistent_states"] == 15

    # Safeguard 2: forced pairwise mode on G-D and on (Q_j=5, q=[2,2,2]) must raise ContractError
    with pytest.raises(ContractError):
        QuboBuilder(PenaltyConfig(capacity_mode="pairwise"), qubit_cap=QUBIT_CAP_HARD).build(inst_gd)

    q5_opts = [[_dummy_option(0)], [_dummy_option(0)], [_dummy_option(0)]]
    q5_cap = np.array([5], dtype=np.int64)
    q5_dem = np.array([2, 2, 2], dtype=np.int64)
    assert not capacity_pairwise_is_exact(q5_opts, q5_cap, q5_dem)
    enc_q5 = plan_capacity_encoding(q5_opts, q5_cap, q5_dem, capacity_mode="auto")
    assert enc_q5 == {0: "slack"}
    assert qubit_count(q5_opts, q5_cap, q5_dem, allow_defer=True) == 6 + 3
    with pytest.raises(ContractError):
        plan_capacity_encoding(q5_opts, q5_cap, q5_dem, capacity_mode="pairwise")

    # Qubit budget guard
    with pytest.raises(QubitBudgetExceeded):
        QuboBuilder(cfg, qubit_cap=9).build(inst_gd)


# ---------------------------------------------------------------------------
# 3. §9.4 Suite: 200 Random Reference Checks, One-Hot, Pairwise, Slack, Decoder
# ---------------------------------------------------------------------------


@pytest.mark.gate3
def test_qubo_coefficients_match_reference_and_onehot_200_instances() -> None:
    rng = make_rng(101)
    cfg = PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="auto")
    builder = QuboBuilder(cfg, qubit_cap=20)

    onehot_checked = 0
    for trial in range(200):
        while True:
            inst = _random_instance(rng, max_jobs=3, max_backends=2, max_cap=3, max_demand=2, zero_costs=(trial < 10))
            if qubit_count(inst.options, inst.capacity, inst.demand, inst.allow_defer, backend_idx=inst.backend_idx) <= 12:
                break
        qp = builder.build(inst)
        Q_ref, off_ref, c_ref, coff_ref = _naive_reference_qubo(inst, 2.0, 2.0)
        assert qp.Q.shape == Q_ref.shape == (qp.n, qp.n)
        assert np.max(np.abs(qp.Q - Q_ref)) < 1e-12
        assert abs(qp.offset - off_ref) < 1e-12
        assert np.max(np.abs(qp.cost_vec - c_ref)) < 1e-12
        assert abs(qp.cost_offset - coff_ref) < 1e-12

        # Exhaustive one-hot & capacity decomposition on all 2^n states for all 200 instances
        onehot_checked += 1
        bits = bits_matrix(qp.n).astype(np.float64)
        econ = bits @ qp.cost_vec
        assign_pen = np.zeros(1 << qp.n, dtype=np.float64)
        for grp in qp.job_groups:
            s_g = np.sum(bits[:, grp], axis=1)
            assign_pen += qp.penalties["A"] * (1.0 - s_g) ** 2

        cap_pen = np.zeros(1 << qp.n, dtype=np.float64)
        enc = qp.penalties["capacity_mode_by_backend"]
        B = qp.penalties["B"]
        for j, mode in enc.items():
            if mode == "none":
                continue
            cap_j = int(inst.capacity[j])
            x_vars = [
                (k, int(inst.demand[ref.job]))
                for k, ref in enumerate(qp.var_index)
                if ref.kind == "x" and ref.opt != DEFER and inst.options[ref.job][ref.opt].backend_idx == inst.backend_idx[j]
            ]
            if mode == "pairwise":
                for a in range(len(x_vars)):
                    k1, q1 = x_vars[a]
                    for b_p in range(a + 1, len(x_vars)):
                        k2, q2 = x_vars[b_p]
                        if q1 + q2 > cap_j:
                            cap_pen += B * bits[:, k1] * bits[:, k2]
            else:
                tot = np.zeros(1 << qp.n, dtype=np.float64)
                for k, q_k in x_vars:
                    tot += float(q_k) * bits[:, k]
                for k, ref in enumerate(qp.var_index):
                    if ref.kind == "slack" and ref.backend == j:
                        tot += float(1 << int(ref.bit)) * bits[:, k]
                cap_pen += B * (tot - float(cap_j)) ** 2

        assert np.max(np.abs(qp.energies() - (econ + assign_pen + cap_pen))) < 1e-11
    assert onehot_checked == 200


@pytest.mark.gate3
def test_pairwise_exactness_500_random_configs_and_slack_q1_to_7() -> None:
    rng = make_rng(202)
    for _ in range(500):
        n_jobs = int(rng.integers(1, 5))
        cap = int(rng.integers(0, 7))
        demands = [int(rng.integers(1, 5)) for _ in range(n_jobs)]
        opts = [[_dummy_option(0)] for _ in range(n_jobs)]
        cap_arr = np.array([cap], dtype=np.int64)
        dem_arr = np.array(demands, dtype=np.int64)

        prod_exact = capacity_pairwise_is_exact(opts, cap_arr, dem_arr)
        ref_exact = _subset_pairwise_exact_bruteforce(demands, cap)
        assert prod_exact == ref_exact

        if sum(demands) > cap and not prod_exact:
            with pytest.raises(ContractError):
                plan_capacity_encoding(opts, cap_arr, dem_arr, capacity_mode="pairwise")

    # Exhaustive binary slack verification for Q_j in {1..7} (4 jobs with demand 2 => total demand 8 > Q_j, always binding)
    builder = QuboBuilder(PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="slack"), qubit_cap=QUBIT_CAP_HARD)
    for q_cap in range(1, 8):
        n_j = 4
        inst = AllocationInstance(
            jobs=[_dummy_job(i) for i in range(n_j)],
            backend_idx=[0],
            options=[[_dummy_option(0)] for _ in range(n_j)],
            raw_cost=[[0.1] for _ in range(n_j)],
            defer_cost=[1.2 for _ in range(n_j)],
            capacity=np.array([q_cap], dtype=np.int64),
            demand=np.array([2, 2, 2, 2], dtype=np.int64),
            global_budget=None,
            now_tick=0,
            allow_defer=True,
            meta={},
        )
        qp = builder.build(inst)
        assert qp.penalties["capacity_mode_by_backend"][0] == "slack"
        bits = bits_matrix(qp.n)
        bits_f = bits.astype(np.float64)
        energies = qp.energies()
        cons = qp.consistent_mask()
        feas = qp.feasible_mask()
        econ = bits_f @ qp.cost_vec
        assign_pen = qp.penalties["A"] * np.sum([(1.0 - np.sum(bits_f[:, grp], axis=1)) ** 2 for grp in qp.job_groups], axis=0)
        cap_pen = energies - econ - assign_pen
        # Check exact slack consistency & zero capacity penalty equivalence on every state
        for b_idx in range(1 << qp.n):
            b_row = bits[b_idx]
            used = sum(int(inst.demand[r.job]) * int(b_row[k]) for k, r in enumerate(qp.var_index) if r.kind == "x" and r.opt == 0)
            s_val = sum((1 << int(r.bit)) * int(b_row[k]) for k, r in enumerate(qp.var_index) if r.kind == "slack")
            one_hot = all(sum(int(b_row[k]) for k in grp) == 1 for grp in qp.job_groups)
            assert bool(feas[b_idx]) == (one_hot and used <= q_cap)
            assert bool(cons[b_idx]) == (one_hot and used <= q_cap and used + s_val == q_cap)
            assert (abs(float(cap_pen[b_idx])) < 1e-11) == (used <= q_cap and used + s_val == q_cap)


@pytest.mark.gate3
def test_decoder_equivalence_200_instances() -> None:
    rng = make_rng(303)
    builder = QuboBuilder(PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="auto"), qubit_cap=12)
    for trial in range(200):
        inst = _random_instance(rng, max_jobs=2, max_backends=2, max_cap=3, max_demand=2, with_global_budget=(trial % 4 == 0))
        qp = builder.build(inst)
        bits = bits_matrix(qp.n)
        feas = qp.feasible_mask()
        obj_vec = qp.objective_vector()
        for idx in range(1 << qp.n):
            alloc = qp.decode(bits[idx])
            assert alloc.feasible == bool(feas[idx])
            if alloc.feasible:
                ok, _ = check_allocation(inst, alloc.assign)
                assert ok
                assert abs(alloc.objective - float(obj_vec[idx])) < 1e-12


# ---------------------------------------------------------------------------
# 4. §9.4 Exact 500-instance BF vs CP-SAT, Penalty Lemma & Slack Mode Analysis
# ---------------------------------------------------------------------------


@pytest.mark.gate3
def test_500_random_instances_brute_force_vs_cpsat_and_penalty_sweeps() -> None:
    rng = make_rng(404)
    cfg_default = PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="auto")
    builder = QuboBuilder(cfg_default, qubit_cap=12)

    compared = 0
    pairwise_checked = 0
    slack_checked = 0

    # 1. 500 random instances <= 12 qubits: brute_force_oracle == CP-SAT < 1e-9
    for _ in range(500):
        while True:
            inst = _random_instance(rng, max_jobs=3, max_backends=2, max_cap=3, max_demand=2)
            if qubit_count(inst.options, inst.capacity, inst.demand, inst.allow_defer, backend_idx=inst.backend_idx) <= 12:
                break
        qp = builder.build(inst)
        _, bf_obj, _ = brute_force_oracle(qp)
        cpsat_obj = _cpsat_reference_solve(inst)
        assert cpsat_obj is not None
        assert abs(bf_obj - cpsat_obj) < 1e-9
        compared += 1

    assert compared == 500

    # 2. Full 500 pairwise-mode instances across kappa in {1.5, 2.0, 4.0, 8.0}
    while pairwise_checked < 500:
        inst = _random_instance(rng, max_jobs=3, max_backends=2, max_cap=3, max_demand=2)
        if not capacity_pairwise_is_exact(inst.options, inst.capacity, inst.demand, backend_idx=inst.backend_idx):
            continue
        if qubit_count(inst.options, inst.capacity, inst.demand, inst.allow_defer, backend_idx=inst.backend_idx) > 12:
            continue
        pairwise_checked += 1
        bf_obj = brute_force_oracle(builder.build(inst))[1]
        for kap in (1.5, 2.0, 4.0, 8.0):
            qp_k = QuboBuilder(PenaltyConfig(kappa_A=kap, kappa_B=kap, capacity_mode="auto"), qubit_cap=12).build(inst)
            e_k = qp_k.energies()
            feas_k = qp_k.feasible_mask()
            obj_k = qp_k.objective_vector()
            min_mask = e_k <= (float(np.min(e_k)) + 1e-12)
            assert bool(np.all(feas_k[min_mask]))
            assert bool(np.all(np.abs(obj_k[min_mask] - bf_obj) < 1e-9))

    # 3. Full 500 slack-mode instances (under conditional theorem assumptions) across kappa in {1.5, 2.0, 4.0, 8.0}
    while slack_checked < 500:
        inst = _random_instance(rng, max_jobs=3, max_backends=2, max_cap=3, max_demand=2)
        if qubit_count(inst.options, inst.capacity, inst.demand, inst.allow_defer, backend_idx=inst.backend_idx, capacity_mode="slack") > 12:
            continue
        enc_s = plan_capacity_encoding(inst.options, inst.capacity, inst.demand, backend_idx=inst.backend_idx, capacity_mode="slack")
        if "slack" not in enc_s.values():
            continue
        slack_checked += 1
        bf_obj = brute_force_oracle(QuboBuilder(PenaltyConfig(capacity_mode="slack"), qubit_cap=12).build(inst))[1]
        for kap in (1.5, 2.0, 4.0, 8.0):
            qp_s = QuboBuilder(PenaltyConfig(kappa_A=kap, kappa_B=kap, capacity_mode="slack"), qubit_cap=12).build(inst)
            assert qp_s.penalties["slack_theorem_conditions_met"] is True
            e_s = qp_s.energies()
            cons_s = qp_s.consistent_mask()
            obj_s = qp_s.objective_vector()
            min_mask = e_s <= (float(np.min(e_s)) + 1e-12)
            assert bool(np.all(cons_s[min_mask]))
            assert bool(np.all(np.abs(obj_s[min_mask] - bf_obj) < 1e-9))

    assert pairwise_checked == 500 and slack_checked == 500

    # Negative control: kappa <= 1 fails feasible-optimum preservation
    inst_neg = AllocationInstance(
        jobs=[_dummy_job(0), _dummy_job(1)],
        backend_idx=[0],
        options=[[_dummy_option(0)], [_dummy_option(0)]],
        raw_cost=[[0.0], [0.0]],
        defer_cost=[1.0, 1.0],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_neg = QuboBuilder(PenaltyConfig(kappa_A=0.5, kappa_B=0.5, capacity_mode="auto"), qubit_cap=12).build(inst_neg)
    assert qp_neg.penalties["slack_theorem_conditions_met"] is False
    assert not bool(qp_neg.feasible_mask()[int(np.argmin(qp_neg.energies()))])


@pytest.mark.gate3
def test_slack_mode_counterexamples_and_tune_penalties() -> None:
    # 1. Strict 1-flip infeasible local-minimum counterexample (q0=2, q1=1, Q0=Q1=2 => binding, n=10 slack bits allocated, kappa=2)
    inst_trap = AllocationInstance(
        jobs=[_dummy_job(0), _dummy_job(1)],
        backend_idx=[0, 1],
        options=[[_dummy_option(0), _dummy_option(1)], [_dummy_option(0), _dummy_option(1)]],
        raw_cost=[[0.0, 0.0], [1.0, 1.0]],
        defer_cost=[1.0, 0.0],
        capacity=np.array([2, 2], dtype=np.int64),
        demand=np.array([2, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_trap = QuboBuilder(PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="slack"), qubit_cap=12).build(inst_trap)
    assert qp_trap.n == 10
    e_trap = qp_trap.energies()
    # j0 on both b0 & b1 (110), j1 on DEFER (001), slack0=0 (00), slack1=0 (00)
    trap_idx = int("1100010000", 2)
    assert not bool(qp_trap.feasible_mask()[trap_idx])
    assert abs(float(e_trap[trap_idx]) - 2.0) < 1e-12
    for bit_pos in range(10):
        nbr_idx = trap_idx ^ (1 << bit_pos)
        assert float(e_trap[nbr_idx]) >= float(e_trap[trap_idx]) + 2.0 - 1e-12

    # 1b. Unit-demand q=1 1-flip infeasible plateau at kappa=2.0 (q=[1, 1], Q0=Q1=1 => binding, n=8)
    inst_p1 = AllocationInstance(
        jobs=[_dummy_job(0), _dummy_job(1)],
        backend_idx=[0, 1],
        options=[[_dummy_option(0), _dummy_option(1)], [_dummy_option(0), _dummy_option(1)]],
        raw_cost=[[0.0, 0.0], [1.0, 1.0]],
        defer_cost=[1.0, 0.0],
        capacity=np.array([1, 1], dtype=np.int64),
        demand=np.array([1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_p1 = QuboBuilder(PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="slack"), qubit_cap=12).build(inst_p1)
    assert qp_p1.n == 8
    e_p1 = qp_p1.energies()
    p1_idx = int("11000100", 2)
    assert abs(float(e_p1[p1_idx]) - 2.0) < 1e-12
    assert all(float(e_p1[p1_idx ^ (1 << bp)]) >= 2.0 - 1e-12 for bp in range(8))

    # 2. Global failure when global_budget binds (global_budget_mode="decoder") at kappa=2.0
    inst_gb = AllocationInstance(
        jobs=[_dummy_job(0)],
        backend_idx=[0],
        options=[[_dummy_option(0, client_cost=10.0)]],
        raw_cost=[[0.2]],
        defer_cost=[1.0],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=5.0,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_gb = QuboBuilder(PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="slack"), qubit_cap=12).build(inst_gb)
    assert qp_gb.penalties["slack_theorem_conditions_met"] is False
    argmin_gb = int(np.argmin(qp_gb.energies()))
    assert not bool(qp_gb.feasible_mask()[argmin_gb])

    # tune_penalties cannot fix unencoded global_budget -> returns tuned=False
    _, rep_gb = tune_penalties(inst_gb, PenaltyConfig(capacity_mode="slack"), kappa0=2.0, growth=1.5, kappa_max=16.0)
    assert rep_gb["tuned"] is False

    # 3. Global failure when allow_defer=False (11-qubit chain counterexample at kappa=2.0)
    inst_nd = AllocationInstance(
        jobs=[_dummy_job(i) for i in range(4)],
        backend_idx=[0, 1, 2, 3],
        options=[
            [_dummy_option(0), _dummy_option(1)],
            [_dummy_option(1), _dummy_option(2)],
            [_dummy_option(2), _dummy_option(3)],
            [_dummy_option(0)],
        ],
        raw_cost=[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0]],
        defer_cost=[2.0, 2.0, 2.0, 2.0],
        capacity=np.array([1, 1, 1, 1], dtype=np.int64),
        demand=np.array([1, 1, 1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=False,
        meta={},
    )
    qp_nd = QuboBuilder(PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="slack"), qubit_cap=12).build(inst_nd)
    assert qp_nd.n == 10  # backend 3 has only 1 option (non-binding -> 'none'), backends 0..2 use 1 slack bit each
    assert qp_nd.penalties["capacity_mode_by_backend"] == {0: "slack", 1: "slack", 2: "slack", 3: "none"}
    assert qp_nd.penalties["slack_theorem_conditions_met"] is False
    _, bf_nd, gmin_nd = brute_force_oracle(qp_nd)
    assert abs(bf_nd - 3.0) < 1e-12
    assert abs(gmin_nd - 2.0) < 1e-12
    assert not bool(qp_nd.feasible_mask()[int(np.argmin(qp_nd.energies()))])

    # tune_penalties succeeds when escalating from kappa0=0.5 on valid deferable instance
    qp_tuned, rep_ok = tune_penalties(inst_trap, PenaltyConfig(capacity_mode="slack"), kappa0=0.5, growth=2.0, kappa_max=16.0)
    assert rep_ok["tuned"] is True
    assert bool(qp_tuned.feasible_mask()[int(np.argmin(qp_tuned.energies()))])


# ---------------------------------------------------------------------------
# 5. Ising Equivalence (200 QUBOs + 200 Random Matrices) & Sign/Bit-Order Negative Tests
# ---------------------------------------------------------------------------


@pytest.mark.gate3
def test_ising_equivalence_200_instances_random_Q_and_sign_negative_tests() -> None:
    rng = make_rng(505)
    builder = QuboBuilder(PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="auto"), qubit_cap=12)

    for _ in range(200):
        while True:
            inst = _random_instance(rng, max_jobs=2, max_backends=2, max_cap=3, max_demand=2)
            if qubit_count(inst.options, inst.capacity, inst.demand, inst.allow_defer, backend_idx=inst.backend_idx) <= 12:
                break
        qp = builder.build(inst)
        ip = qubo_to_ising(qp)
        assert ip.scale >= 1e-12
        e_qubo = qp.energies()
        e_ising = ising_energies(ip)
        assert np.max(np.abs(e_ising - e_qubo)) < 1e-9

        # Pauli term reconstruction equivalence
        coeffs, wires = pauli_terms(ip)
        bits = bits_matrix(ip.n).astype(np.float64)
        z = 1.0 - 2.0 * bits
        e_pauli = np.zeros(1 << ip.n, dtype=np.float64)
        for c, w in zip(coeffs, wires):
            if not w:
                e_pauli += c
            elif len(w) == 1:
                e_pauli += c * z[:, w[0]]
            else:
                e_pauli += c * z[:, w[0]] * z[:, w[1]]
        assert np.max(np.abs(e_pauli - e_qubo)) < 1e-9

    # 200 random upper-triangular Q & offset matrices (n=2..12)
    base_inst = _random_instance(rng, max_jobs=1, max_backends=1, max_cap=1, max_demand=1)
    for _ in range(200):
        n_rand = int(rng.integers(2, 13))
        Q_rand = np.triu(rng.normal(0.0, 2.0, size=(n_rand, n_rand)))
        off_rand = float(rng.normal(0.0, 1.0))
        qp_rand = builder.build(base_inst)
        qp_rand.n = n_rand
        qp_rand.Q = Q_rand
        qp_rand.offset = off_rand
        qp_rand._energies_cache = None
        ip_rand = qubo_to_ising(qp_rand)
        assert np.max(np.abs(ising_energies(ip_rand) - qp_rand.energies())) < 1e-9

    # Negative test 1: inverted spin convention x = (1 + Z)/2 (i.e. z = 2x - 1) MUST fail
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["G-C"]
    expected_gc = np.array([golden["expected_energies"][format(idx, "02b")] for idx in range(4)], dtype=np.float64)
    h_gc = np.array(golden["h"], dtype=np.float64)
    j01_gc = float(golden["J"][0][1])
    off_gc = float(golden["offset_ising"])

    b_gc = bits_matrix(2).astype(np.float64)
    z_wrong = 2.0 * b_gc - 1.0
    e_wrong_spin = off_gc + z_wrong @ h_gc + j01_gc * z_wrong[:, 0] * z_wrong[:, 1]
    assert np.max(np.abs(e_wrong_spin - expected_gc)) > 0.5

    # Negative test 2: LSB-first bit order MUST fail asymmetric QUBO/Ising G-C correspondence
    bits_lsb = np.fliplr(b_gc)
    z_lsb = 1.0 - 2.0 * bits_lsb
    e_lsb = off_gc + z_lsb @ h_gc + j01_gc * z_lsb[:, 0] * z_lsb[:, 1]
    assert np.max(np.abs(e_lsb - expected_gc)) > 0.5


# ---------------------------------------------------------------------------
# 6. §20 Gate 3: 1,000 Random Queues Window Cap Property Test (incl. Slack Bits)
# ---------------------------------------------------------------------------


@pytest.mark.gate3
def test_build_instance_1000_random_queues_qubit_cap_with_slack() -> None:
    rng = make_rng(606)
    catalog = load_catalog(REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")
    weights = _weights_balanced()
    chance = ChanceConfig(enabled=False)
    pen_cfg = PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="auto")

    built_count = 0
    slack_seen = 0
    for q_idx in range(1000):
        states: list[BackendState] = []
        for spec in catalog:
            m = BackendModel(spec, make_rng(q_idx * 10 + len(states)))
            m.state.provisioned = bool(rng.random() < 0.85)
            m.state.available = True
            states.append(m.state)
        if not any(s.provisioned for s in states):
            states[0].provisioned = True

        n_queue = int(rng.integers(1, 9))
        queue = [
            _dummy_job(
                job_id=i,
                arrival_tick=int(rng.integers(0, 4)),
                n_qubits=int(rng.integers(2, 12)),
                depth=int(rng.integers(15, 120)),
                shots=int(rng.integers(2000, 6000)),
                deadline_tick=int(rng.integers(25, 60)),
                budget=400.0,
                min_fidelity=0.50,
                priority=int(rng.integers(1, 4)),
                classical_ok=bool(rng.random() < 0.5),
            )
            for i in range(n_queue)
        ]
        cap = int(rng.choice([8, 10, 12, 14]))
        policy = ("fcfs", "edf", "priority_edf")[q_idx % 3]
        inst, outside = build_instance(
            queue,
            states,
            now=4,
            weights=weights,
            policy=policy,
            qubit_cap=cap,
            chance=chance,
        )
        if inst is None:
            continue
        built_count += 1
        assert len(inst.jobs) + len(outside) == len(queue)
        q_cnt = qubit_count(inst.options, inst.capacity, inst.demand, inst.allow_defer, backend_idx=inst.backend_idx)
        assert q_cnt <= cap
        assert q_cnt == inst.meta["qubit_count"]
        qp = QuboBuilder(pen_cfg, qubit_cap=cap).build(inst)
        assert qp.n == q_cnt <= cap
        if any(m == "slack" for m in qp.penalties["capacity_mode_by_backend"].values()):
            slack_seen += 1

    assert built_count > 500
    assert slack_seen > 0


# ---------------------------------------------------------------------------
# 7. Phase 3 Review Hardening & Adversarial Regression Tests (F-1 .. F-7)
# ---------------------------------------------------------------------------


@pytest.mark.gate3
def test_f1_decode_strict_binary_and_shape_validation() -> None:
    inst = AllocationInstance(
        jobs=[_dummy_job(0)],
        backend_idx=[0],
        options=[[_dummy_option(0)]],
        raw_cost=[[0.2]],
        defer_cost=[1.0],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp = QuboBuilder(PenaltyConfig(), qubit_cap=12).build(inst)
    assert qp.n == 2

    # Valid exact 1D representations (uint8, int64, exact binary float 0.0/1.0)
    a0 = qp.decode(np.array([1, 0], dtype=np.uint8))
    a1 = qp.decode([0, 1])
    a2 = qp.decode(np.array([0.0, 1.0], dtype=np.float64))
    assert a0.feasible and a0.assign == [0] and abs(a0.objective - 0.2) < 1e-12
    assert a1.feasible and a1.assign == [DEFER] and abs(a1.objective - 1.0) < 1e-12
    assert a2 == a1

    # Non-one-hot valid bitstrings -> feasible=False, objective=+inf
    bad_zero = qp.decode([0, 0])
    bad_two = qp.decode([1, 1])
    assert not bad_zero.feasible and math.isinf(bad_zero.objective)
    assert not bad_two.feasible and math.isinf(bad_two.objective)

    # Fractional, integer overflow/wrap, negative, bool, NaN, string, 2D, and wrong-length inputs -> ContractError
    for bad_bits in (
        [0.5, 1.0],
        [256, 0],
        [-1, 1],
        [2, 0],
        [True, False],
        ["0", "1"],
        [float("nan"), 0.0],
        [float("inf"), 0.0],
        np.array([[0, 1]], dtype=np.uint8),
        [0],
        [0, 1, 0],
        np.int64(1),
    ):
        with pytest.raises(ContractError):
            qp.decode(bad_bits)  # type: ignore[arg-type]


@pytest.mark.gate3
def test_f2_f5_global_budget_and_integer_validation_consistency() -> None:
    job = _dummy_job(0)
    opt = _dummy_option(0, client_cost=10.0)
    base_inst = AllocationInstance(
        jobs=[job],
        backend_idx=[0],
        options=[[opt]],
        raw_cost=[[0.2]],
        defer_cost=[1.0],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_base = QuboBuilder(PenaltyConfig(), qubit_cap=12).build(base_inst)

    # Invalid global_budget (NaN, inf, -inf, negative, bool, string) rejected everywhere
    for bad_gb in (float("nan"), float("inf"), float("-inf"), -0.5, True, False, "10.0"):
        bad_inst = AllocationInstance(
            jobs=[job],
            backend_idx=[0],
            options=[[opt]],
            raw_cost=[[0.2]],
            defer_cost=[1.0],
            capacity=np.array([1], dtype=np.int64),
            demand=np.array([1], dtype=np.int64),
            global_budget=bad_gb,  # type: ignore[arg-type]
            now_tick=0,
            allow_defer=True,
            meta={},
        )
        with pytest.raises(ContractError):
            QuboBuilder(PenaltyConfig(), qubit_cap=12).build(bad_inst)
        with pytest.raises(ContractError):
            check_allocation(bad_inst, [0])
        with pytest.raises(ContractError):
            feasible_mask_bits(bad_inst, qp_base.var_index, qp_base.n)
        with pytest.raises(ContractError):
            build_instance([job], [], 0, _weights_balanced(), "fcfs", 12, global_budget=bad_gb)  # type: ignore[arg-type]

    # global_budget == 0.0 is valid -> only DEFER is feasible across mask, check_allocation, and decode
    zero_gb = AllocationInstance(
        jobs=[job],
        backend_idx=[0],
        options=[[opt]],
        raw_cost=[[0.2]],
        defer_cost=[1.0],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=0.0,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_z = QuboBuilder(PenaltyConfig(), qubit_cap=12).build(zero_gb)
    assert qp_z.penalties["slack_theorem_conditions_met"] is False
    feas = qp_z.feasible_mask()
    bits = bits_matrix(qp_z.n)
    for b_idx in range(1 << qp_z.n):
        dec = qp_z.decode(bits[b_idx])
        assert dec.feasible == bool(feas[b_idx])
        if b_idx == int("01", 2):
            assert dec.feasible and dec.assign == [DEFER]
        elif b_idx == int("10", 2):
            ok, _ = check_allocation(zero_gb, [0])
            assert not dec.feasible and not ok and abs(dec.objective - 0.2) < 1e-12

    # F-5: public feasibility functions must reject float, bool, negative, or zero demand/capacity
    for bad_cap in (np.array([1.9]), np.array([-1], dtype=np.int64), np.array([True])):
        with pytest.raises(ContractError):
            capacity_pairwise_is_exact([[opt]], bad_cap, np.array([1], dtype=np.int64))
        with pytest.raises(ContractError):
            plan_capacity_encoding([[opt]], bad_cap, np.array([1], dtype=np.int64))
        with pytest.raises(ContractError):
            qubit_count([[opt]], bad_cap, np.array([1], dtype=np.int64), True)
        bad_c_inst = AllocationInstance([job], [0], [[opt]], [[0.2]], [1.0], bad_cap, np.array([1], dtype=np.int64), None, 0, True, {})
        with pytest.raises(ContractError):
            check_allocation(bad_c_inst, [0])
        with pytest.raises(ContractError):
            feasible_mask_bits(bad_c_inst, qp_base.var_index, qp_base.n)

    for bad_dem in (np.array([1.2]), np.array([0], dtype=np.int64), np.array([-1], dtype=np.int64), np.array([True])):
        with pytest.raises(ContractError):
            capacity_pairwise_is_exact([[opt]], np.array([2], dtype=np.int64), bad_dem)
        with pytest.raises(ContractError):
            plan_capacity_encoding([[opt]], np.array([2], dtype=np.int64), bad_dem)
        with pytest.raises(ContractError):
            qubit_count([[opt]], np.array([2], dtype=np.int64), bad_dem, True)
        bad_d_inst = AllocationInstance([job], [0], [[opt]], [[0.2]], [1.0], np.array([2], dtype=np.int64), bad_dem, None, 0, True, {})
        with pytest.raises(ContractError):
            check_allocation(bad_d_inst, [0])
        with pytest.raises(ContractError):
            feasible_mask_bits(bad_d_inst, qp_base.var_index, qp_base.n)


@pytest.mark.gate3
def test_f4_qubo_to_ising_rejects_lower_triangular_and_nonfinite() -> None:
    inst = AllocationInstance(
        jobs=[_dummy_job(0)],
        backend_idx=[0],
        options=[[_dummy_option(0)]],
        raw_cost=[[0.2]],
        defer_cost=[1.0],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_sym = QuboBuilder(PenaltyConfig(), qubit_cap=12).build(inst)
    qp_sym.Q = 0.5 * (qp_sym.Q + qp_sym.Q.T)
    with pytest.raises(ContractError):
        qubo_to_ising(qp_sym)

    qp_nan = QuboBuilder(PenaltyConfig(), qubit_cap=12).build(inst)
    qp_nan.Q[0, 1] = float("nan")
    with pytest.raises(ContractError):
        qubo_to_ising(qp_nan)


@pytest.mark.gate3
def test_f3_f7_adversarial_malformed_instances_boundaries_and_costs(tmp_path: Path) -> None:
    weights = _weights_balanced()
    job = _dummy_job(0)
    opt = _dummy_option(0)
    builder = QuboBuilder(PenaltyConfig(), qubit_cap=12)

    # F-7: raw_cost_matrix invalid slots / missing keys / length mismatches -> ContractError
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt]], weights, now=0, defer_inputs={"jobs": [job], "slots_by_backend": {1: 2}, "E_ref": 50.0})
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt]], weights, now=0, defer_inputs={"jobs": [job], "slots_by_backend": [], "E_ref": 50.0})
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt]], weights, now=0, defer_inputs={"jobs": [job], "slots_by_backend": {0: 0}, "E_ref": 50.0})
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt]], weights, now=0, defer_inputs={"jobs": [job], "slots_by_backend": {0: True}, "E_ref": 50.0})
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt]], weights, now=0, defer_inputs={"jobs": [], "E_ref": 50.0})
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt]], weights, now=0, defer_inputs="invalid")  # type: ignore[arg-type]

    # Empty & malformed AllocationInstance checks
    with pytest.raises(ContractError):
        builder.build(AllocationInstance([], [0], [], [], [], np.array([1], dtype=np.int64), np.zeros(0, dtype=np.int64), None, 0, True, {}))
    with pytest.raises(ContractError):
        builder.build(AllocationInstance([job], [0], [[opt], [opt]], [[0.1]], [1.0], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, True, {}))
    with pytest.raises(ContractError):
        builder.build(AllocationInstance([job], [0], [[opt]], [[0.1, 0.2]], [1.0], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, True, {}))
    with pytest.raises(ContractError):
        builder.build(AllocationInstance([job], [0], [[_dummy_option(99)]], [[0.1]], [1.0], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, True, {}))
    with pytest.raises(ContractError):
        builder.build(AllocationInstance([job], [0], [[]], [[]], [1.0], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, False, {}))
    with pytest.raises(ContractError):
        builder.build(AllocationInstance([job], [0], [[opt]], [[float("nan")]], [1.0], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, True, {}))
    with pytest.raises(ContractError):
        builder.build(AllocationInstance([job], [0], [[opt]], [[0.1]], [float("inf")], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, True, {}))
    for bad_k in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ContractError):
            QuboBuilder(PenaltyConfig(kappa_A=bad_k), qubit_cap=12).build(
                AllocationInstance([job], [0], [[opt]], [[0.1]], [1.0], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, True, {})
            )

    # Malformed calibration JSON & missing key; E_ref propagation through eligible_options / build_instance
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    missing_key_json = tmp_path / "nokey.json"
    missing_key_json.write_text('{"other": 1}', encoding="utf-8")
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt]], weights, now=0, defer_inputs={"jobs": [job], "calibration_path": bad_json})
    with pytest.raises(ContractError):
        raw_cost_matrix([[opt]], weights, now=0, defer_inputs={"jobs": [job], "calibration_path": missing_key_json})

    catalog = load_catalog(REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")
    states = [BackendModel(sp, make_rng(idx)).state for idx, sp in enumerate(catalog)]
    # Empty queue / unprovisioned backends -> (None, queue); invalid policy / negative qubit_cap -> ContractError
    assert build_instance([], states, 0, weights, "fcfs", 12) == (None, [])
    for st in states:
        st.provisioned = False
    inst_none, out_none = build_instance([job], states, 0, weights, "fcfs", 12)
    assert inst_none is None and out_none == [job]
    for st in states:
        st.provisioned = True
    with pytest.raises(ContractError):
        build_instance([job], states, 0, weights, "invalid_policy", 12)  # type: ignore[arg-type]
    with pytest.raises(ContractError):
        build_instance([job], states, 0, weights, "fcfs", -1)
    with pytest.raises(ContractError):
        eligible_options(job, states, 0, 0.0, weights, ChanceConfig(), e_ref=-1.0)
    with pytest.raises(ContractError):
        build_instance([job], states, 0, weights, "fcfs", 12, e_ref=0.0)

    # build_instance forced capacity_mode="pairwise" must reject an inexact binding window (4 unit jobs on Q=1 or Q=3)
    qpu_mid = states[1]  # slots=2
    for st in states:
        st.provisioned = st is qpu_mid
    jobs_4 = [_dummy_job(i, n_qubits=4, depth=20, shots=2000, deadline_tick=50, budget=400.0) for i in range(4)]
    with pytest.raises(ContractError):
        build_instance(jobs_4, states, 0, weights, "fcfs", 14, chance=ChanceConfig(enabled=False), capacity_mode="pairwise")

    # Q_j = 0 binding boundary: 0 slack bits, auto -> slack, pairwise -> ContractError, DEFER only feasible
    inst_q0 = AllocationInstance(
        jobs=[job],
        backend_idx=[0],
        options=[[opt]],
        raw_cost=[[0.0]],
        defer_cost=[1.0],
        capacity=np.array([0], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_q0 = builder.build(inst_q0)
    assert qp_q0.n == 2
    assert qp_q0.penalties["capacity_mode_by_backend"] == {0: "slack"}
    assert qp_q0.feasible_mask().tolist() == [False, True, False, False]
    assert qp_q0.consistent_mask().tolist() == [False, True, False, False]
    assert qp_q0.decode(bits_matrix(2)[int(np.argmin(qp_q0.energies()))]).assign == [DEFER]
    with pytest.raises(ContractError):
        QuboBuilder(PenaltyConfig(capacity_mode="pairwise"), qubit_cap=12).build(inst_q0)

    # Mixed-mode var_index ordering: x variables contiguous per job, then slack vars ordered by backend then bit
    inst_mix = AllocationInstance(
        jobs=[_dummy_job(0), _dummy_job(1), _dummy_job(2), _dummy_job(3)],
        backend_idx=[10, 20, 30],  # 10: none (Q=4), 20: pairwise (Q=1, q=[1,1]), 30: slack (Q=3, q=[1,1,1,1])
        options=[
            [_dummy_option(10), _dummy_option(30)],
            [_dummy_option(20), _dummy_option(30)],
            [_dummy_option(20), _dummy_option(30)],
            [_dummy_option(30)],
        ],
        raw_cost=[[0.1, 0.2], [0.1, 0.2], [0.1, 0.2], [0.2]],
        defer_cost=[1.0, 1.0, 1.0, 1.0],
        capacity=np.array([4, 1, 3], dtype=np.int64),
        demand=np.array([1, 1, 1, 1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp_mix = QuboBuilder(PenaltyConfig(capacity_mode="auto"), qubit_cap=14).build(inst_mix)
    assert qp_mix.penalties["capacity_mode_by_backend"] == {0: "none", 1: "pairwise", 2: "slack"}
    assert qp_mix.n == 11 + 2  # 4+3+3+2+... = (2+1)+(2+1)+(2+1)+(1+1)=11 x-vars + 2 slack bits
    x_refs = [r for r in qp_mix.var_index if r.kind == "x"]
    s_refs = [r for r in qp_mix.var_index if r.kind == "slack"]
    assert len(x_refs) == 11 and qp_mix.var_index[:11] == x_refs and qp_mix.var_index[11:] == s_refs
    assert [(r.backend, r.bit) for r in s_refs] == [(2, 0), (2, 1)]

    # Production c_max edge cases: all-zero -> 1.0, near-zero (5e-7) -> 1.0, threshold (1e-6) -> 1e-6
    for raw_c, d_c, exp_cmax in ((0.0, 0.0, 1.0), (0.0, 5e-7, 1.0), (0.0, 1e-6, 1e-6)):
        inst_cm = AllocationInstance(
            jobs=[job],
            backend_idx=[0],
            options=[[opt]],
            raw_cost=[[raw_c]],
            defer_cost=[d_c],
            capacity=np.array([1], dtype=np.int64),
            demand=np.array([1], dtype=np.int64),
            global_budget=None,
            now_tick=0,
            allow_defer=True,
            meta={},
        )
        qp_cm = builder.build(inst_cm)
        assert abs(qp_cm.c_max - exp_cmax) < 1e-15
        assert abs(qp_cm.penalties["A"] - 2.0 * exp_cmax) < 1e-15


@pytest.mark.gate3
def test_complex_and_large_integer_validation() -> None:
    weights = _weights_balanced()
    job = _dummy_job(0)
    opt = _dummy_option(0)
    inst = AllocationInstance(
        jobs=[job],
        backend_idx=[0],
        options=[[opt]],
        raw_cost=[[0.2]],
        defer_cost=[1.0],
        capacity=np.array([1], dtype=np.int64),
        demand=np.array([1], dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=True,
        meta={},
    )
    qp = QuboBuilder(PenaltyConfig(), qubit_cap=12).build(inst)

    # 1. QuboProblem.decode rejects complex numbers and large/overflowing integers
    for bad_bits in (
        [1 + 0j, 0 + 0j],
        np.array([1 + 0j, 0j], dtype=np.complex128),
        [2**53 + 1, 0],
        [2**60, 0],
        [2**100, 0],
        [float(2**53), 0.0],
        [257, 0],
    ):
        with pytest.raises(ContractError):
            qp.decode(bad_bits)  # type: ignore[arg-type]

    # 2. E_ref and global_budget reject complex scalars (incl. np.complex128) and huge overflowing ints
    for bad_scalar in (1 + 2j, 58.5 + 0j, np.complex128(58.5 + 0j), 10**400, 2**1024):
        with pytest.raises(ContractError):
            raw_cost_matrix([[opt]], weights, now=0, defer_inputs={"jobs": [job], "E_ref": bad_scalar})
        bad_gb_inst = AllocationInstance(
            jobs=[job],
            backend_idx=[0],
            options=[[opt]],
            raw_cost=[[0.2]],
            defer_cost=[1.0],
            capacity=np.array([1], dtype=np.int64),
            demand=np.array([1], dtype=np.int64),
            global_budget=bad_scalar,  # type: ignore[arg-type]
            now_tick=0,
            allow_defer=True,
            meta={},
        )
        with pytest.raises(ContractError):
            QuboBuilder(PenaltyConfig(), qubit_cap=12).build(bad_gb_inst)
        with pytest.raises(ContractError):
            check_allocation(bad_gb_inst, [0])
        with pytest.raises(ContractError):
            feasible_mask_bits(bad_gb_inst, qp.var_index, qp.n)
        with pytest.raises(ContractError):
            build_instance([job], [], 0, weights, "fcfs", 12, global_budget=bad_scalar)  # type: ignore[arg-type]

    # 3. capacity and demand reject complex arrays, object huge ints, and uint64 > int64.max overflow
    for bad_arr in (
        np.array([1 + 0j], dtype=np.complex128),
        np.array([2**100], dtype=object),
        np.array([2**63 + 1], dtype=np.uint64),
    ):
        with pytest.raises(ContractError):
            capacity_pairwise_is_exact([[opt]], bad_arr, np.array([1], dtype=np.int64))
        with pytest.raises(ContractError):
            plan_capacity_encoding([[opt]], bad_arr, np.array([1], dtype=np.int64))
        with pytest.raises(ContractError):
            qubit_count([[opt]], bad_arr, np.array([1], dtype=np.int64), True)
        with pytest.raises(ContractError):
            capacity_pairwise_is_exact([[opt]], np.array([2], dtype=np.int64), bad_arr)
        bad_arr_inst = AllocationInstance([job], [0], [[opt]], [[0.2]], [1.0], bad_arr, np.array([1], dtype=np.int64), None, 0, True, {})
        with pytest.raises(ContractError):
            check_allocation(bad_arr_inst, [0])
        with pytest.raises(ContractError):
            feasible_mask_bits(bad_arr_inst, qp.var_index, qp.n)
        with pytest.raises(ContractError):
            QuboBuilder(PenaltyConfig(), qubit_cap=12).build(bad_arr_inst)

    # 4. raw_cost, defer_cost, kappa, and qubo_to_ising reject complex values and huge overflowing integers
    for bad_num in (1 + 2j, np.complex128(2 + 0j), 10**400, 2**1024):
        with pytest.raises(ContractError):
            QuboBuilder(PenaltyConfig(), qubit_cap=12).build(
                AllocationInstance([job], [0], [[opt]], [[bad_num]], [1.0], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, True, {})  # type: ignore[list-item]
            )
        with pytest.raises(ContractError):
            QuboBuilder(PenaltyConfig(), qubit_cap=12).build(
                AllocationInstance([job], [0], [[opt]], [[0.2]], [bad_num], np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), None, 0, True, {})  # type: ignore[list-item]
            )
        with pytest.raises(ContractError):
            QuboBuilder(PenaltyConfig.model_construct(kappa_A=bad_num), qubit_cap=12).build(inst)  # type: ignore[arg-type]

    qp_bad_q = QuboBuilder(PenaltyConfig(), qubit_cap=12).build(inst)
    qp_bad_q.Q = np.array([[1 + 2j, 0.0], [0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ContractError):
        qubo_to_ising(qp_bad_q)
    qp_bad_q.Q = np.array([[10**400, 0], [0, 1]], dtype=object)
    with pytest.raises(ContractError):
        qubo_to_ising(qp_bad_q)
