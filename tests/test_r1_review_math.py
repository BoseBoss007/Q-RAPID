"""Independent mathematical verification tests for Design Review R1 (§9, §14.3)."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = REPO_ROOT / "tests" / "golden" / "r1_golden_vectors.json"


def _load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _compute_c_max(cost_vec: np.ndarray) -> float:
    raw_max = float(np.max(cost_vec)) if cost_vec.size > 0 else 0.0
    return 1.0 if raw_max < 1e-6 else raw_max


def _pairwise_is_exact_ref(demands: list[int], capacity: int) -> bool:
    """Reference subset vs pairwise exactness check for a single backend (N_w <= 4 => <= 16 subsets)."""
    n_jobs = len(demands)
    if sum(demands) <= capacity:
        return True
    pair_conflicts = {
        (i, j)
        for i in range(n_jobs)
        for j in range(i + 1, n_jobs)
        if demands[i] + demands[j] > capacity
    }
    for mask in range(1, 1 << n_jobs):
        subset = [i for i in range(n_jobs) if (mask >> i) & 1]
        if sum(demands[i] for i in subset) > capacity:
            has_pair_conflict = any(
                (subset[a], subset[b]) in pair_conflicts
                for a in range(len(subset))
                for b in range(a + 1, len(subset))
            )
            if not has_pair_conflict:
                return False
    return True


@pytest.mark.review
def test_r1_golden_ga_assignment() -> None:
    ga = _load_golden()["G-A"]
    Q = np.array(ga["Q"], dtype=np.float64)
    offset = float(ga["offset"])
    costs = np.array(ga["shifted_costs"], dtype=np.float64)
    A = float(ga["A"])

    assert _compute_c_max(costs) == pytest.approx(ga["c_max"], abs=1e-12)
    for bitstr, expected_e in ga["expected_energies"].items():
        x = np.array([int(ch) for ch in bitstr], dtype=np.float64)
        e_qubo = float(x @ Q @ x + offset)
        e_direct = float(np.dot(costs, x) + A * (1.0 - np.sum(x)) ** 2)
        assert abs(e_qubo - expected_e) < 1e-12
        assert abs(e_direct - expected_e) < 1e-12


@pytest.mark.review
def test_r1_golden_gb_pairwise_and_two_symmetric_minimisers() -> None:
    gb = _load_golden()["G-B"]
    Q = np.array(gb["Q"], dtype=np.float64)
    offset = float(gb["offset"])
    costs = np.array(gb["shifted_costs"], dtype=np.float64)
    A = float(gb["A"])
    B = float(gb["B"])

    assert _compute_c_max(costs) == pytest.approx(gb["c_max"], abs=1e-12)
    minimisers: list[str] = []
    min_energy = float("inf")

    for bits in itertools.product((0, 1), repeat=4):
        bitstr = "".join(str(b) for b in bits)
        x = np.array(bits, dtype=np.float64)
        e_qubo = float(x @ Q @ x + offset)
        e_direct = float(
            np.dot(costs, x)
            + A * ((1 - bits[0] - bits[1]) ** 2 + (1 - bits[2] - bits[3]) ** 2)
            + B * bits[0] * bits[2]
        )
        assert abs(e_qubo - gb["expected_energies"][bitstr]) < 1e-12
        assert abs(e_direct - gb["expected_energies"][bitstr]) < 1e-12

        if e_qubo < min_energy - 1e-12:
            min_energy = e_qubo
            minimisers = [bitstr]
        elif abs(e_qubo - min_energy) <= 1e-12:
            minimisers.append(bitstr)

    assert min_energy == pytest.approx(gb["min_energy"], abs=1e-12)
    assert sorted(minimisers) == sorted(gb["minimisers"])
    assert len(minimisers) == 2
    # Both global minimisers must be feasible
    for bitstr in minimisers:
        b = [int(ch) for ch in bitstr]
        assert b[0] + b[1] == 1
        assert b[2] + b[3] == 1
        assert b[0] + b[2] <= 1


@pytest.mark.review
def test_r1_golden_gc_ising_equivalence() -> None:
    gc = _load_golden()["G-C"]
    Q = np.array(gc["Q"], dtype=np.float64)
    offset_q = float(gc["offset_qubo"])
    h = np.array(gc["h"], dtype=np.float64)
    J = np.array(gc["J"], dtype=np.float64)
    offset_i = float(gc["offset_ising"])

    # Verify Ising formula coefficients
    assert h[0] == pytest.approx(-Q[0, 0] / 2.0 - Q[0, 1] / 4.0, abs=1e-12)
    assert h[1] == pytest.approx(-Q[1, 1] / 2.0 - Q[0, 1] / 4.0, abs=1e-12)
    assert J[0, 1] == pytest.approx(Q[0, 1] / 4.0, abs=1e-12)
    assert offset_i == pytest.approx(offset_q + (Q[0, 0] + Q[1, 1]) / 2.0 + Q[0, 1] / 4.0, abs=1e-12)

    for bitstr, expected_e in gc["expected_energies"].items():
        x = np.array([int(ch) for ch in bitstr], dtype=np.float64)
        z = 1.0 - 2.0 * x
        e_qubo = float(x @ Q @ x + offset_q)
        e_ising = float(np.dot(h, z) + J[0, 1] * z[0] * z[1] + offset_i)
        assert abs(e_qubo - expected_e) < 1e-12
        assert abs(e_ising - expected_e) < 1e-12


@pytest.mark.review
def test_r1_golden_gd_exhaustive_qubo_assignment_capacity_slack() -> None:
    gd = _load_golden()["G-D"]
    n = int(gd["n"])
    Q_j = int(gd["Q_j"])
    demands = gd["demands"]
    costs = np.array(gd["shifted_costs"], dtype=np.float64)
    A = float(gd["A"])
    B = float(gd["B"])

    assert not _pairwise_is_exact_ref(demands, Q_j)

    # Construct complete QUBO using §9.1 rules
    Q = np.zeros((n, n), dtype=np.float64)
    offset = 0.0
    for k in range(n):
        Q[k, k] += costs[k]
    for i in range(4):
        k0, k1 = 2 * i, 2 * i + 1
        Q[k0, k0] -= A
        Q[k1, k1] -= A
        Q[k0, k1] += 2.0 * A
        offset += A

    slack_idx = [0, 2, 4, 6, 8, 9]
    slack_w = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    offset += B * (Q_j**2)
    for a_i, ia in enumerate(slack_idx):
        Q[ia, ia] += B * (slack_w[a_i] ** 2 - 2.0 * Q_j * slack_w[a_i])
        for b_i in range(a_i + 1, len(slack_idx)):
            ib = slack_idx[b_i]
            Q[ia, ib] += 2.0 * B * slack_w[a_i] * slack_w[b_i]

    feasible_count = 0
    consistent_count = 0
    for b in range(1 << n):
        bits = [(b >> (n - 1 - k)) & 1 for k in range(n)]
        x = np.array(bits, dtype=np.float64)
        e_qubo = float(x @ Q @ x + offset)

        econ = float(np.dot(costs, x))
        assign_pen = A * sum((1 - bits[2 * i] - bits[2 * i + 1]) ** 2 for i in range(4))
        used_cap = bits[0] + bits[2] + bits[4] + bits[6]
        slack_val = bits[8] + 2 * bits[9]
        cap_pen = B * ((used_cap + slack_val - Q_j) ** 2)

        # Complete QUBO matches decomposition
        assert abs(e_qubo - (econ + assign_pen + cap_pen)) < 1e-12

        # Assignment constraints
        one_hot = all(bits[2 * i] + bits[2 * i + 1] == 1 for i in range(4))
        assert (assign_pen == 0.0) == one_hot

        # Capacity and slack consistency
        cap_ok = used_cap <= Q_j
        exact_slack = cap_ok and (slack_val == Q_j - used_cap)
        assert (cap_pen == 0.0) == exact_slack

        if one_hot and cap_ok:
            feasible_count += 1
            if exact_slack:
                consistent_count += 1
                assert abs(e_qubo - econ) < 1e-12

    assert feasible_count == gd["expected_feasible_states"]
    assert consistent_count == gd["expected_consistent_states"]


@pytest.mark.review
def test_r1_cmax_zero_and_near_zero_penalty_rule() -> None:
    cases = _load_golden()["c_max_edge_cases"]
    for case in cases:
        costs = np.array(case["shifted_costs"], dtype=np.float64)
        c_max = _compute_c_max(costs)
        assert c_max == pytest.approx(case["expected_c_max"], abs=1e-12), case["label"]
        A = case["kappa_A"] * c_max
        B = case["kappa_B"] * c_max
        assert A == pytest.approx(case["expected_A"], abs=1e-12), case["label"]
        assert B == pytest.approx(case["expected_B"], abs=1e-12), case["label"]
        # Verify penalty dominates shifted costs whenever kappa > 1
        assert float(np.max(costs)) < A
        assert float(np.max(costs)) < B


@pytest.mark.review
def test_r1_pairwise_counterexample_q5_three_jobs_demand_2() -> None:
    ex = _load_golden()["pairwise_counterexample_q5"]
    Q_j = int(ex["capacity_Q_j"])
    demands = ex["demands"]

    # Every pair fits (2 + 2 = 4 <= 5), yet 3 jobs exceed capacity (6 > 5)
    for i in range(len(demands)):
        for j in range(i + 1, len(demands)):
            assert demands[i] + demands[j] <= Q_j
    assert sum(demands) > Q_j

    is_exact = _pairwise_is_exact_ref(demands, Q_j)
    assert is_exact is ex["expected_pairwise_exact"]
    capacity_mode = "pairwise" if is_exact else "slack"
    assert capacity_mode == ex["expected_capacity_mode"]

    slack_bits = math.ceil(math.log2(Q_j + 1))
    assert slack_bits == ex["expected_slack_bits"]
    assert [1 << b for b in range(slack_bits)] == ex["expected_slack_weights"]
