"""Gate 5 tests: Quantum engines, Policy A routing, init accounting, VQE, QAOA, sampling, fallback, Track A (§20)."""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qrapid.allocation.feasibility import check_allocation
from qrapid.core.config import PenaltyConfig, load_config
from qrapid.core.constants import MEM_CEILING_MB, QUBIT_CAP_HARD, memory_estimate_mb
from qrapid.core.errors import ContractError, QubitBudgetExceeded
from qrapid.core.runtime import peak_rss_mb
from qrapid.core.seeding import make_rng
from qrapid.core.types import DEFER, AllocationInstance, Job, OptionEstimate
from qrapid.envs.instance_factory import (
    TRACK_A_CLASSES,
    generate_track_a_instance,
    generate_track_a_suite,
    sample_optimizer_device,
)
from qrapid.quantum.ansatz import (
    AnsatzSpec,
    GateOp,
    OptimizerDeviceSpec,
    device_edges,
    fixed_hea,
    initial_state,
    initial_state_ops,
    onehot_prep_ops,
)
from qrapid.quantum.decoder import decode_bits
from qrapid.quantum.engines import (
    DensityMatrixReference,
    FastSimEngine,
    NoisyEngineWrapper,
    PennyLaneEngine,
    apply_level1_noise,
    execute_concrete_ops,
    unpermute_statevector,
)
from qrapid.quantum.ising import IsingProblem, ising_energies, qubo_to_ising
from qrapid.quantum.qaoa import QAOAResult, qaoa_probabilities, run_qaoa
from qrapid.quantum.qubo import QuboBuilder, QuboProblem, bits_matrix
from qrapid.quantum.resources import (
    circuit_counts,
    initial_state_counts,
    qaoa_gate_counts,
    qaoa_logical_ops,
    route_sequence,
)
from qrapid.quantum.sampling import best_feasible, rank_candidates, sample_bitstrings, unpermute_samples
from qrapid.quantum.vqe import VQEConfig, VQEResult, normalize_energy, run_vqe
from qrapid.solvers.fallback import FallbackReason, solve_round
from experiments.track_a_solver_benchmark import ALL_TRACK_A_METHODS, run_track_a_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Independent reference helpers (do NOT reuse production routing or gate code)
# ---------------------------------------------------------------------------


def _ref_unitary_1q(kind: str, theta: float) -> np.ndarray:
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    if kind == "RX":
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    if kind == "RY":
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if kind == "RZ":
        return np.diag([np.exp(-1j * theta / 2.0), np.exp(1j * theta / 2.0)]).astype(np.complex128)
    if kind == "H":
        return np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    raise ValueError(kind)


def _ref_full_matrix_1q(u2: np.ndarray, wire: int, n: int) -> np.ndarray:
    ops = [u2 if q == wire else np.eye(2, dtype=np.complex128) for q in range(n)]
    out = ops[0]
    for m in ops[1:]:
        out = np.kron(out, m)
    return out


def _ref_full_matrix_2q(kind: str, a: int, b: int, n: int) -> np.ndarray:
    dim = 1 << n
    M = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        ba = (col >> (n - 1 - a)) & 1
        bb = (col >> (n - 1 - b)) & 1
        if kind == "CZ":
            M[col, col] = -1.0 if (ba == 1 and bb == 1) else 1.0
        elif kind == "CNOT":
            row = col ^ (1 << (n - 1 - b)) if ba == 1 else col
            M[row, col] = 1.0
        else:
            raise ValueError(kind)
    return M


def _make_simple_qubo(*, n_jobs: int = 2, n_opts: int = 2, cap: int = 1, allow_defer: bool = True) -> QuboProblem:
    jobs = [
        Job(
            job_id=i,
            arrival_tick=0,
            n_qubits=4,
            depth=20,
            n_1q=20,
            n_2q=10,
            shots=1024,
            deadline_tick=20,
            budget=10.0,
            min_fidelity=0.75,
            priority=2,
            classical_ok=False,
        )
        for i in range(n_jobs)
    ]
    opts = []
    rc = []
    dc = []
    for i in range(n_jobs):
        j_opts = []
        j_rc = []
        for b in range(n_opts):
            j_opts.append(
                OptionEstimate(
                    backend_idx=b,
                    exec_ticks=1.0,
                    exec_sigma_ticks=0.1,
                    wait_ticks=0.0,
                    completion_tick=1.0,
                    completion_sigma=0.1,
                    client_cost=2.0 + 0.5 * b,
                    energy=5.0,
                    est_fidelity=0.95 - 0.02 * b,
                    fid_sigma=0.01,
                    p_late=0.01,
                    p_fid=0.02,
                    p_budget=0.01,
                    p_viol=0.02,
                    op_cost=1.0,
                    provider_profit=1.0 + 0.5 * b,
                    free_slots_after=1,
                )
            )
            j_rc.append(0.2 + 0.3 * b + 0.1 * i)
        opts.append(j_opts)
        rc.append(j_rc)
        dc.append(1.5)
    inst = AllocationInstance(
        jobs=jobs,
        backend_idx=list(range(n_opts)),
        options=opts,
        raw_cost=rc,
        defer_cost=dc,
        capacity=np.full(n_opts, cap, dtype=np.int64),
        demand=np.ones(n_jobs, dtype=np.int64),
        global_budget=None,
        now_tick=0,
        allow_defer=allow_defer,
        meta={"source": "unit_test"},
    )
    return QuboBuilder(PenaltyConfig(capacity_mode="auto", tune=False), qubit_cap=QUBIT_CAP_HARD).build(inst)


# ---------------------------------------------------------------------------
# Gate 5 Tests #1 - #3: Unitaries, Truth Tables, AnsatzSpec, Device Edges
# ---------------------------------------------------------------------------


@pytest.mark.gate5
def test_single_and_two_qubit_gates_and_ansatz_contracts() -> None:
    """Verify RX/RY/RZ/CNOT/CZ against exact Kronecker matrices + AnsatzSpec/device_edges/CRY rejection."""
    n = 3
    theta = np.array([0.37, -1.12, 2.05], dtype=np.float64)
    ops = (
        GateOp("RX", (0,), 0),
        GateOp("RY", (1,), 1),
        GateOp("RZ", (2,), 2),
        GateOp("CNOT", (0, 2)),
        GateOp("CZ", (1, 2)),
        GateOp("CNOT", (2, 1)),
    )
    spec = AnsatzSpec(n_qubits=n, init="zero", ops=ops)
    assert spec.n_params() == 3
    assert spec.depth() == 4

    # JSON round-trip & appended()
    rt = AnsatzSpec.from_dict(spec.to_dict())
    assert rt == spec
    app = spec.appended(GateOp("CZ", (0, 1)))
    assert len(app.ops) == len(spec.ops) + 1

    # Compare FastSimEngine statevector against independent full-matrix product
    psi0 = initial_state(spec)
    sv = FastSimEngine(n).statevector(spec, theta, psi0)
    U_ref = np.eye(1 << n, dtype=np.complex128)
    for op in ops:
        if op.param_idx is not None:
            mat = _ref_full_matrix_1q(_ref_unitary_1q(op.kind, float(theta[op.param_idx])), op.wires[0], n)
        else:
            mat = _ref_full_matrix_2q(op.kind, op.wires[0], op.wires[1], n)
        U_ref = mat @ U_ref
    psi_ref = U_ref @ psi0
    assert np.max(np.abs(sv - psi_ref)) < 1e-13
    assert abs(float(np.sum(np.abs(sv) ** 2)) - 1.0) < 1e-12

    # CNOT and CZ computational basis truth tables (MSB-first)
    eng2 = FastSimEngine(2)
    cnot_spec = AnsatzSpec(2, "zero", (GateOp("CNOT", (0, 1)),))
    cz_spec = AnsatzSpec(2, "zero", (GateOp("CZ", (0, 1)),))
    for basis_in, expected_cnot, sign_cz in [(0, 0, 1.0), (1, 1, 1.0), (2, 3, 1.0), (3, 2, -1.0)]:
        bv = np.zeros(4, dtype=np.complex128)
        bv[basis_in] = 1.0
        out_cnot = eng2.statevector(cnot_spec, np.array([]), bv)
        out_cz = eng2.statevector(cz_spec, np.array([]), bv)
        assert abs(out_cnot[expected_cnot] - 1.0) < 1e-14
        assert abs(out_cz[basis_in] - sign_cz) < 1e-14

    # device_edges determinism & synthetic heavy_hex_like max degree <= 3 (D3)
    for n_nodes in range(1, 15):
        e1 = device_edges("heavy_hex_like", n_nodes)
        e2 = device_edges("heavy_hex_like", n_nodes)
        assert e1 == e2
        deg = [0] * n_nodes
        for u, v in e1:
            assert u < v
            deg[u] += 1
            deg[v] += 1
        assert max(deg, default=0) <= 3

    # CRY: counts 2 two-qubit gates structurally, MUST raise ContractError in Phase 5 execution (D4)
    cry_spec = AnsatzSpec(2, "zero", (GateOp("CRY", (0, 1), 0),))
    assert cry_spec.n_two_qubit() == 2
    assert circuit_counts(cry_spec)["n_2q"] == 2
    with pytest.raises(ContractError):
        eng2.probs(cry_spec, np.array([0.5]), initial_state(cry_spec))
    with pytest.raises(ContractError):
        PennyLaneEngine(2).probs(cry_spec, np.array([0.5]), initial_state(cry_spec))


# ---------------------------------------------------------------------------
# Gate 5 Test #4: 100-Case FastSimEngine <-> PennyLaneEngine Parity & Backprop
# ---------------------------------------------------------------------------


@pytest.mark.gate5
def test_fastsim_vs_pennylane_parity_100_cases_and_grad() -> None:
    """FastSimEngine and PennyLaneEngine must agree within 1e-9 across 100 circuits at n in {4, 8, 12}."""
    rng = make_rng(504)
    counts_by_n = {4: 34, 8: 33, 12: 33}
    for n, n_cases in counts_by_n.items():
        fast = FastSimEngine(n)
        pl = PennyLaneEngine(n, "default.qubit")
        edges = device_edges("ring", n)
        for _ in range(n_cases):
            layers = int(rng.integers(1, 3))
            ops: list[GateOp] = []
            p_idx = 0
            for _ in range(layers):
                for q in range(n):
                    kind = ("RX", "RY", "RZ")[int(rng.integers(0, 3))]
                    ops.append(GateOp(kind, (q,), p_idx))  # type: ignore[arg-type]
                    p_idx += 1
                for u, v in edges:
                    kind2 = "CNOT" if int(rng.integers(0, 2)) == 0 else "CZ"
                    ops.append(GateOp(kind2, (u, v)))  # type: ignore[arg-type]
            init_kind = ("zero", "hadamard")[int(rng.integers(0, 2))]
            spec = AnsatzSpec(n, init_kind, tuple(ops))  # type: ignore[arg-type]
            theta = rng.uniform(-math.pi, math.pi, size=spec.n_params())
            psi0 = initial_state(spec)
            p_fast = fast.probs(spec, theta, psi0)
            p_pl = pl.probs(spec, theta, psi0)
            assert abs(float(np.sum(p_fast)) - 1.0) < 1e-12
            assert abs(float(np.sum(p_pl)) - 1.0) < 1e-12
            assert float(np.max(np.abs(p_fast - p_pl))) < 1e-9

    # value_and_grad vs central finite difference on default.qubit, plus lightning.qubit rejection
    spec4 = fixed_hea(4, 2, device_edges("line", 4), init="hadamard")
    pl4 = PennyLaneEngine(4, "default.qubit")
    theta4 = rng.uniform(-1.0, 1.0, size=spec4.n_params())
    e_diag4 = rng.normal(0.0, 2.0, size=16)
    e_val, grad = pl4.value_and_grad(spec4, theta4, e_diag4)
    eps = 1e-6
    for k in range(len(theta4)):
        tp = theta4.copy(); tp[k] += eps
        tm = theta4.copy(); tm[k] -= eps
        ep = float(np.dot(pl4.probs(spec4, tp, initial_state(spec4)), e_diag4))
        em = float(np.dot(pl4.probs(spec4, tm, initial_state(spec4)), e_diag4))
        assert abs(grad[k] - (ep - em) / (2.0 * eps)) < 1e-7
    assert abs(e_val - float(np.dot(pl4.probs(spec4, theta4, initial_state(spec4)), e_diag4))) < 1e-12

    with pytest.raises(ContractError):
        PennyLaneEngine(4, "lightning.qubit").value_and_grad(spec4, theta4, e_diag4)
    with pytest.raises(ContractError):
        onehot_spec = fixed_hea(4, 1, [(0, 1)], init="onehot_w")
        pl4.value_and_grad(onehot_spec, np.zeros(4), e_diag4, init_state=None)


# ---------------------------------------------------------------------------
# Gate 5 Tests #5 - #6: Initial States, Exact W-Prep Circuit, G-B Limitation
# ---------------------------------------------------------------------------


@pytest.mark.gate5
def test_initial_states_onehot_prep_circuit_and_gb_limitation() -> None:
    """Verify zero/hadamard/onehot_w normalization, exact {RY, CNOT} prep circuit for m=1..5, and G-B < 1."""
    # Exact analytical {RY, CNOT} W-state preparation check for m = 1..5 and multi-group + slack
    for m in range(1, 6):
        prep_ops = onehot_prep_ops([list(range(m))], m)
        psi_zero = np.zeros(1 << m, dtype=np.complex128); psi_zero[0] = 1.0
        sv_prep = execute_concrete_ops(m, prep_ops, psi_zero)
        expected = np.zeros(1 << m, dtype=np.complex128)
        for k in range(m):
            expected[1 << (m - 1 - k)] = 1.0 / math.sqrt(float(m))
        assert float(np.max(np.abs(sv_prep - expected))) < 1e-12

        counts = initial_state_counts("onehot_w", m, job_groups=[list(range(m))])
        assert counts["init_n_1q"] == (1 if m == 1 else 2 * (m - 1))
        assert counts["init_ideal_n_2q"] == (0 if m == 1 else 2 * m - 3)
        assert counts["init_n_2q"] == counts["init_ideal_n_2q"]

    # Multi-group + slack: G0=(0,), G1=(1,2,3,4), S=(5,6)
    n_multi = 7
    groups_multi = [(0,), (1, 2, 3, 4)]
    ops_multi = initial_state_ops("onehot_w", n_multi, job_groups=groups_multi)
    psi0_m = np.zeros(1 << n_multi, dtype=np.complex128); psi0_m[0] = 1.0
    sv_multi = execute_concrete_ops(n_multi, ops_multi, psi0_m)
    dummy_qp_like_sv = np.zeros(1 << n_multi, dtype=np.complex128)
    for b_idx in [1, 2, 3, 4]:
        dummy_qp_like_sv[(1 << (n_multi - 1 - 0)) | (1 << (n_multi - 1 - b_idx))] = 0.5
    assert float(np.max(np.abs(sv_multi - dummy_qp_like_sv))) < 1e-12
    ic_multi = initial_state_counts("onehot_w", n_multi, job_groups=groups_multi)
    assert ic_multi["init_n_1q"] == 1 + 2 * 3
    assert ic_multi["init_ideal_n_2q"] == 0 + (2 * 4 - 3)

    # Golden G-B capacity-binding limitation: 2 jobs * 2 options, Q_0=1, Q_1=2 (1010 violates Q_0)
    gv = json.loads((REPO_ROOT / "tests" / "golden" / "r1_golden_vectors.json").read_text(encoding="utf-8"))
    gb = gv["G-B"]
    assert gb["n"] == 4 and gb["minimisers"] == ["0110", "1001"]
    qp_gb = _make_simple_qubo(n_jobs=2, n_opts=2, cap=1, allow_defer=False)
    qp_gb.instance.capacity = np.array([1, 2], dtype=np.int64)
    qp_gb = QuboBuilder(PenaltyConfig(capacity_mode="auto", tune=False), qubit_cap=QUBIT_CAP_HARD).build(qp_gb.instance)
    assert qp_gb.n == 4
    psi_w = initial_state(AnsatzSpec(4, "onehot_w", ()), qp_gb)
    p_w = np.abs(psi_w) ** 2
    assert abs(float(np.sum(p_w)) - 1.0) < 1e-12
    p_alloc_feas_w = float(np.sum(p_w[qp_gb.feasible_mask()]))
    assert p_alloc_feas_w < 1.0
    assert abs(p_alloc_feas_w - 0.75) < 1e-12


# ---------------------------------------------------------------------------
# Gate 5 Tests #7 - #10: VQE Equivalence, Variational Bounds, Stopping, Shots
# ---------------------------------------------------------------------------


@pytest.mark.gate5
def test_vqe_energy_convergence_termination_and_shot_determinism() -> None:
    """Verify VQE Ising equivalence, monotonicity, bounds, stopping rules, degeneracy, and shot determinism."""
    qp = _make_simple_qubo(n_jobs=2, n_opts=2, cap=1, allow_defer=False)
    ip = qubo_to_ising(qp)
    assert float(np.max(np.abs(qp.energies() - ising_energies(ip)))) < 1e-12

    spec = fixed_hea(qp.n, 2, device_edges("line", qp.n), init="hadamard")
    eng = FastSimEngine(qp.n)

    # 1. COBYLA convergence & variational bound + p_alloc_feas / p_qubo_consistent invariants
    cfg_cob = VQEConfig(optimizer="cobyla", mode="ideal", max_evals=80, shots_final=256, time_limit_s=5.0, patience=15, tol=1e-4)
    res_cob = run_vqe(qp, spec, eng, cfg_cob, make_rng(11))
    assert isinstance(res_cob, VQEResult)
    e_diag = qp.energies()
    assert res_cob.n_evals <= cfg_cob.max_evals
    assert all(b <= a + 1e-12 for a, b in zip(res_cob.energy_trace, res_cob.energy_trace[1:]))
    assert res_cob.best_energy >= float(np.min(e_diag)) - 1e-9
    assert abs(res_cob.p_alloc_feas - float(np.sum(res_cob.probs[qp.feasible_mask()]))) < 1e-12
    assert res_cob.p_qubo_consistent <= res_cob.p_alloc_feas + 1e-12
    assert res_cob.samples.shape == (256, qp.n)
    assert res_cob.samples.dtype == np.uint8

    # 2. Stopping rule: max_evals
    cfg_max = VQEConfig(optimizer="spsa", mode="ideal", max_evals=5, shots_final=32, patience=100, tol=0.0, time_limit_s=10.0)
    res_max = run_vqe(qp, spec, eng, cfg_max, make_rng(12))
    assert res_max.n_evals == 5
    assert not res_max.timed_out

    # 3. Stopping rule: timeout
    cfg_to = VQEConfig(optimizer="cobyla", mode="ideal", max_evals=100, shots_final=32, time_limit_s=0.0, patience=100, tol=0.0)
    res_to = run_vqe(qp, spec, eng, cfg_to, make_rng(13))
    assert res_to.timed_out is True
    assert res_to.n_evals >= 1

    # 4. Stopping rule: rolling patience convergence (zeros theta_init with no-op param circuit converges quickly)
    noop_spec = AnsatzSpec(2, "zero", (GateOp("RZ", (0,), 0), GateOp("RZ", (1,), 1)))
    qp2 = QuboProblem(
        n=2,
        Q=np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64),
        offset=0.5,
        var_index=qp.var_index[:2],
        job_groups=[[0, 1]],
        cost_vec=np.array([0.0, 1.0]),
        cost_offset=0.0,
        c_max=1.0,
        penalties={},
        e_lb=0.5,
        e_ub=3.5,
        instance=qp.instance,
    )
    cfg_conv = VQEConfig(
        optimizer="spsa", mode="ideal", max_evals=60, shots_final=32, patience=4, tol=1e-2, theta_init="zeros", time_limit_s=5.0
    )
    res_conv = run_vqe(qp2, noop_spec, FastSimEngine(2), cfg_conv, make_rng(14))
    assert res_conv.converged is True
    assert res_conv.n_evals < cfg_conv.max_evals

    # 5. e_ub == e_lb degeneracy safeguard (D4)
    assert math.isfinite(normalize_energy(1.0, 1.0, 1.0))
    assert normalize_energy(1.0, 1.0, 1.0) == 0.0

    # 6. Shot-mode RNG reproducibility & Adam validation (D2)
    cfg_shot = VQEConfig(optimizer="spsa", mode="shot", max_evals=20, shots_in_loop=64, shots_final=128)
    r_s1 = run_vqe(qp, spec, eng, cfg_shot, make_rng(99))
    r_s2 = run_vqe(qp, spec, eng, cfg_shot, make_rng(99))
    assert r_s1.energy_trace == r_s2.energy_trace
    assert np.array_equal(r_s1.samples, r_s2.samples)

    cfg_adam = VQEConfig(optimizer="adam", mode="ideal", max_evals=12, shots_final=64)
    res_adam = run_vqe(qp, spec, PennyLaneEngine(qp.n, "default.qubit"), cfg_adam, make_rng(22))
    assert res_adam.n_evals <= 12
    with pytest.raises(ContractError):
        run_vqe(qp, spec, eng, cfg_adam, make_rng(22))
    with pytest.raises(ContractError):
        run_vqe(qp, spec, PennyLaneEngine(qp.n, "default.qubit"), VQEConfig(optimizer="adam", mode="shot"), make_rng(22))
    noisy_pl = NoisyEngineWrapper(PennyLaneEngine(qp.n, "default.qubit"), OptimizerDeviceSpec(noise_level=1, p2q=0.01))
    with pytest.raises(ContractError):
        run_vqe(qp, spec, noisy_pl, cfg_adam, make_rng(22))


# ---------------------------------------------------------------------------
# Gate 5 Tests #11 - #12: QAOA Mixers & All 8 Policy A Dynamic Routing Tests
# ---------------------------------------------------------------------------


@pytest.mark.gate5
def test_qaoa_unitaries_mixers_and_all_8_policy_a_routing_tests() -> None:
    """Verify QAOA gamma=beta=0, XY Hamming-weight preservation, and all 8 Policy A routing/equivalence cases."""
    qp = _make_simple_qubo(n_jobs=2, n_opts=2, cap=1, allow_defer=False)
    ip = qubo_to_ising(qp)
    dev_ideal = OptimizerDeviceSpec(topology="all_to_all", noise_level=0)

    # QAOA gamma = beta = 0 uniform distribution & energy = mean(e_diag)
    init_h = initial_state(AnsatzSpec(qp.n, "hadamard", ()))
    p_unif = qaoa_probabilities(ip, 2, np.zeros(4), init_h, dev_ideal, mixer="x")
    assert float(np.max(np.abs(p_unif - 1.0 / (1 << qp.n)))) < 1e-12
    assert abs(float(np.dot(p_unif, qp.energies())) - float(np.mean(qp.energies()))) < 1e-12

    # QAOA XY mixer preserves Hamming weight = 1 in each job group from onehot_w
    init_w = initial_state(AnsatzSpec(qp.n, "onehot_w", ()), qp)
    p_xy = qaoa_probabilities(ip, 2, np.array([0.4, 0.7, 0.3, -0.5]), init_w, dev_ideal, mixer="xy", qp=qp)
    bm = bits_matrix(qp.n)
    onehot_mask = np.ones(1 << qp.n, dtype=bool)
    for g in qp.job_groups:
        onehot_mask &= np.sum(bm[:, g], axis=1) == 1
    assert float(np.sum(p_xy[~onehot_mask])) < 1e-12

    # QAOAResult from run_qaoa (D1)
    qres = run_qaoa(qp, 1, VQEConfig(optimizer="cobyla", max_evals=25, shots_final=64), make_rng(31), dev_ideal, mixer="xy")
    assert isinstance(qres, QAOAResult)
    assert qres.p == 1 and qres.mixer == "xy"
    assert qres.counts["routing_swaps"] == 0

    # Shared helper verifying logical vs Policy A physical statevector equivalence (Test #7 & #8)
    def assert_routed_equivalence(
        n: int,
        ops: list[tuple[str, tuple[int, ...], float | None]],
        topo: str,
        init_sv: np.ndarray | None = None,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        dev = OptimizerDeviceSpec(topology=topo, noise_level=0)  # type: ignore[arg-type]
        if init_sv is None:
            psi0 = np.zeros(1 << n, dtype=np.complex128); psi0[0] = 1.0
        else:
            psi0 = init_sv
        routed = route_sequence(n, ops, dev)
        assert sorted(routed.pi) == list(range(n))
        assert sorted(routed.inv_pi) == list(range(n))
        for l_idx, p_idx in enumerate(routed.pi):
            assert routed.inv_pi[p_idx] == l_idx
        psi_log = execute_concrete_ops(n, ops, psi0)
        psi_phys = execute_concrete_ops(n, routed.routed_ops, psi0)
        psi_unperm = unpermute_statevector(psi_phys, routed.pi, n)
        assert float(np.max(np.abs(psi_unperm - psi_log))) < 1e-12
        # Also verify sample bitstring unpermutation preserves bitstring distribution
        bm_n = bits_matrix(n)
        idx = int(np.argmax(np.abs(psi_log)))
        idx_phys = int(np.argmax(np.abs(psi_phys)))
        unperm_row = unpermute_samples(bm_n[idx_phys : idx_phys + 1], routed.pi)[0]
        assert np.array_equal(unperm_row, bm_n[idx])
        return routed, psi_log, psi_unperm

    # Test #1: Non-adjacent 2Q gate on line (CNOT(0, 2) on n=3 -> 1 SWAP, pi=[1, 0, 2])
    ops1 = [("RY", (0,), 0.4), ("RY", (2,), 0.9), ("CNOT", (0, 2), None)]
    r1, _, _ = assert_routed_equivalence(3, ops1, "line")
    assert r1.routing_swaps == 1 and r1.ideal_n_2q == 1 and r1.n_2q == 4 and r1.pi == (1, 0, 2)

    # Test #2: Two consecutive non-adjacent gates sharing a logical qubit
    ops2a = [("RY", (0,), 0.5), ("RY", (1,), 0.2), ("RY", (2,), 0.8), ("CNOT", (0, 2), None), ("CNOT", (1, 2), None)]
    r2a, _, _ = assert_routed_equivalence(3, ops2a, "line")
    assert r2a.routing_swaps == 2 and r2a.n_2q == 2 + 6
    ops2b = [("RY", (0,), 0.3), ("RY", (2,), 0.6), ("RY", (3,), 1.1), ("CNOT", (0, 3), None), ("CNOT", (0, 2), None)]
    r2b, _, _ = assert_routed_equivalence(4, ops2b, "line")
    assert r2b.routing_swaps == 2 and r2b.pi == (2, 0, 1, 3)

    # Test #3: Dynamic Policy A vs Policy B restoration ([(0,2),(0,1),(0,2)] on line -> 1 SWAP vs 4)
    ops3 = [("RY", (0,), 0.5), ("RY", (2,), 0.7), ("CNOT", (0, 2), None), ("CNOT", (0, 1), None), ("CNOT", (0, 2), None)]
    r3, _, _ = assert_routed_equivalence(3, ops3, "line")
    assert r3.routing_swaps == 1 and r3.pi == (1, 0, 2)

    # Test #4: Row-major grid row-boundary operation (n=6, CNOT(2,3) -> d=3 -> 2 SWAPs)
    ops4 = [("RY", (2,), 0.4), ("RY", (3,), 0.8), ("CNOT", (2, 3), None)]
    r4, _, _ = assert_routed_equivalence(6, ops4, "grid")
    assert r4.routing_swaps == 2 and r4.pi == (1, 2, 0, 3, 4, 5)

    # Test #5: Routed onehot_w preparation (n=4 grid, G0=(0,1,2), S=(3,)) -> 1 SWAP, init_n_2q=6, pi=[1,0,2,3]
    dev_grid = OptimizerDeviceSpec(topology="grid", noise_level=0)
    prep5 = onehot_prep_ops([(0, 1, 2)], 4)
    r5, _, _ = assert_routed_equivalence(4, prep5, "grid")
    assert r5.routing_swaps == 1 and r5.ideal_n_2q == 3 and r5.n_2q == 6 and r5.pi == (1, 0, 2, 3)
    ic5 = initial_state_counts("onehot_w", 4, dev_grid, job_groups=[(0, 1, 2)])
    assert ic5["init_routing_swaps"] == 1 and ic5["init_n_2q"] == 6

    # Test #6: QAOA 3-qubit XY clique on line (p=1 -> swaps=3, n_1q=28, ideal_n_2q=15, n_2q=24, pi=[0,2,1])
    ip3_clique = IsingProblem(
        n=3,
        h=np.array([0.3, -0.4, 0.5]),
        J=np.array([[0.0, 0.2, 0.2], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0]]),
        offset=0.0,
        scale=0.5,
    )
    dev_line = OptimizerDeviceSpec(topology="line", noise_level=0)
    prep_xy, layers_xy = qaoa_logical_ops(ip3_clique, 1, "xy", job_groups=[(0, 1, 2)], gammas=[0.25], betas=[0.4])
    r6, _, _ = assert_routed_equivalence(3, prep_xy + layers_xy, "line")
    qc_xy = qaoa_gate_counts(ip3_clique, 1, dev_line, mixer="xy", job_groups=[(0, 1, 2)])
    assert qc_xy["init_n_1q"] == 4 and qc_xy["init_n_2q"] == 3 and qc_xy["init_routing_swaps"] == 0
    assert qc_xy["layers_routing_swaps"] == 3 and qc_xy["routing_swaps"] == 3
    assert qc_xy["n_1q"] == 28 and qc_xy["ideal_n_2q"] == 15 and qc_xy["n_2q"] == 24
    assert qc_xy["pi_final"] == [0, 2, 1] and r6.pi == (0, 2, 1)

    # Also verify V2 §14.7 3-qubit/2-edge X-mixer checks + missing qp ContractError for XY
    ip3_chain = IsingProblem(
        n=3,
        h=np.array([0.2, -0.3, 0.4]),
        J=np.array([[0.0, 0.5, 0.0], [0.0, 0.0, -0.25], [0.0, 0.0, 0.0]]),
        offset=0.0,
        scale=0.5,
    )
    qc_chain = qaoa_gate_counts(ip3_chain, 2, dev_line, mixer="x")
    assert qc_chain["init_n_1q"] == 3 and qc_chain["n_1q"] == 3 + 16
    assert qc_chain["ideal_n_2q"] == 8 and qc_chain["routing_swaps"] == 0 and qc_chain["n_2q"] == 8
    ip3_nonadj = IsingProblem(
        n=3,
        h=np.array([0.2, -0.3, 0.4]),
        J=np.array([[0.0, 0.5, 0.25], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        offset=0.0,
        scale=0.5,
    )
    qc_nonadj = qaoa_gate_counts(ip3_nonadj, 2, dev_line, mixer="x")
    assert qc_nonadj["routing_swaps"] == 1 and qc_nonadj["n_2q"] == 4 * 2 + 3
    assert qaoa_gate_counts(ip3_nonadj, 2, dev_ideal, mixer="x")["routing_swaps"] == 0
    with pytest.raises(ContractError):
        qaoa_gate_counts(ip3_chain, 1, dev_line, mixer="xy")

    # Fast QAOA vs explicitly routed Policy A statevector parity on nonzero gamma/beta
    p_fast_xy = qaoa_probabilities(ip, 1, np.array([0.35, -0.25]), init_w, dev_ideal, mixer="xy", qp=qp)
    prep_q, lay_q = qaoa_logical_ops(ip, 1, "xy", qp=qp, gammas=[0.35], betas=[-0.25])
    r_q, psi_q, _ = assert_routed_equivalence(qp.n, lay_q, "line", init_sv=execute_concrete_ops(qp.n, prep_q, np.eye(1 << qp.n, dtype=np.complex128)[0]))
    assert float(np.max(np.abs(p_fast_xy - np.abs(psi_q) ** 2))) < 1e-12


# ---------------------------------------------------------------------------
# Gate 5 Test #13: Level-1 Noise Consistency & 50-Case Level-1 vs Level-2 Probe
# ---------------------------------------------------------------------------


@pytest.mark.gate5
def test_level1_noise_consistency_and_50_case_level2_discrepancy() -> None:
    """Verify Level-1 noise shared-helper parity, p=0 identity, no double-counting, and record 50-case L1-vs-L2."""
    qp = _make_simple_qubo(n_jobs=2, n_opts=2, cap=1, allow_defer=False)
    ip = qubo_to_ising(qp)
    spec_h = fixed_hea(qp.n, 2, device_edges("line", qp.n), init="hadamard")
    spec_w = fixed_hea(qp.n, 2, device_edges("line", qp.n), init="onehot_w")
    theta = np.linspace(0.1, 0.8, spec_h.n_params())
    init_h = initial_state(spec_h, qp)
    init_w = initial_state(spec_w, qp)

    # 1. Zero-noise identity at noise_level == 1 (p1q = p2q = p_ro = 0.0)
    dev_zero = OptimizerDeviceSpec(topology="line", p1q=0.0, p2q=0.0, p_ro=0.0, noise_level=1)
    fast = FastSimEngine(qp.n)
    p_id = fast.probs(spec_h, theta, init_h)
    p_noisy_zero = NoisyEngineWrapper(fast, dev_zero, qp=qp).probs(spec_h, theta, init_h)
    assert float(np.max(np.abs(p_noisy_zero - p_id))) == 0.0

    # Verify grid routing parity at noise_level=0 vs noise_level=1 with p=0 (H-1 regression check)
    from qrapid.quantum.vqe import build_fast_engine_for_device

    _, qp_grid = generate_track_a_instance("A3_max", "val", 0, base_seed=7)
    dev_grid_l0 = OptimizerDeviceSpec(topology="grid", noise_level=0)
    dev_grid_l1_p0 = OptimizerDeviceSpec(topology="grid", p1q=0.0, p2q=0.0, p_ro=0.0, noise_level=1)
    spec_grid = fixed_hea(qp_grid.n, 2, device_edges("grid", qp_grid.n), init="onehot_w")
    res_l0 = run_vqe(
        qp_grid,
        spec_grid,
        build_fast_engine_for_device(qp_grid.n, dev_grid_l0, qp=qp_grid),
        VQEConfig(optimizer="cobyla", max_evals=10, shots_final=32),
        make_rng(77),
    )
    res_l1 = run_vqe(
        qp_grid,
        spec_grid,
        build_fast_engine_for_device(qp_grid.n, dev_grid_l1_p0, qp=qp_grid),
        VQEConfig(optimizer="cobyla", max_evals=10, shots_final=32),
        make_rng(77),
    )
    assert res_l0.counts == res_l1.counts
    assert res_l0.counts["routing_swaps"] > 0

    # L-2 / L-3 edge validation checks
    with pytest.raises(ContractError):
        route_sequence(3, [("H", (0, 1), None)], dev_zero)
    with pytest.raises(ContractError):
        route_sequence(3, [("CNOT", (0, 1), None)], dev_zero, init_pi=[True, False, 2])  # type: ignore[list-item]
    with pytest.raises(ContractError):
        execute_concrete_ops(3, [("CNOT", (0, 0), None)], np.eye(8, dtype=np.complex128)[0])
    with pytest.raises(ContractError):
        AnsatzSpec(3, "onehot_w", ()).n_two_qubit(qp)

    # 2. D6-L1 explicit (init_n_1q, init_n_2q) without qp gives identical result to qp supplied
    dev_l1 = OptimizerDeviceSpec(topology="line", p1q=0.002, p2q=0.02, p_ro=0.01, noise_level=1)
    ic_w = initial_state_counts("onehot_w", qp.n, dev_l1, qp=qp)
    p_with_qp = NoisyEngineWrapper(fast, dev_l1, qp=qp).probs(spec_w, theta, init_w)
    p_with_counts = NoisyEngineWrapper(
        fast, dev_l1, init_n_1q=ic_w["init_n_1q"], init_n_2q=ic_w["init_n_2q"]
    ).probs(spec_w, theta, init_w)
    assert float(np.max(np.abs(p_with_qp - p_with_counts))) == 0.0
    with pytest.raises(ContractError):
        NoisyEngineWrapper(fast, dev_l1, qp=None).probs(spec_w, theta, init_w)

    # 3. Shared helper parity between NoisyEngineWrapper and direct apply_level1_noise / run_qaoa counts
    qc_x = qaoa_gate_counts(ip, 1, dev_l1, mixer="x")
    p_qaoa_id = qaoa_probabilities(ip, 1, np.array([0.4, 0.3]), init_h, OptimizerDeviceSpec(topology="line", noise_level=0), mixer="x")
    p_qaoa_l1 = qaoa_probabilities(ip, 1, np.array([0.4, 0.3]), init_h, dev_l1, mixer="x", counts=qc_x)
    p_direct = apply_level1_noise(p_qaoa_id, qp.n, qc_x["n_1q"], qc_x["n_2q"], dev_l1)
    assert float(np.max(np.abs(p_qaoa_l1 - p_direct))) == 0.0

    # 4. Strict monotonic decay toward uniform distribution when adding prep or circuit gates
    p_more_gates = apply_level1_noise(p_id, qp.n, n_1q=20, n_2q=12, device=dev_l1)
    p_fewer_gates = apply_level1_noise(p_id, qp.n, n_1q=10, n_2q=6, device=dev_l1)
    unif = np.full(1 << qp.n, 1.0 / (1 << qp.n))
    assert float(np.sum(np.abs(p_more_gates - unif))) < float(np.sum(np.abs(p_fewer_gates - unif)))

    # 5. DensityMatrixReference enforces n <= 8
    with pytest.raises(QubitBudgetExceeded):
        DensityMatrixReference(9, OptimizerDeviceSpec(noise_level=2, p2q=0.01))

    # 6. 50-case Level-1 vs Level-2 validation at n <= 8 (measured and recorded to FINDINGS.md; no threshold)
    rng = make_rng(513)
    tv_list: list[float] = []
    dp_feas_list: list[float] = []
    feas_mask4 = qp.feasible_mask()
    for _ in range(50):
        n_q = int(rng.choice([4, 6]))
        layers = int(rng.integers(1, 3))
        topo = ("line", "ring", "grid")[int(rng.integers(0, 3))]
        dev_cmp1 = OptimizerDeviceSpec(topology=topo, p1q=0.001, p2q=0.02, p_ro=0.01, noise_level=1)  # type: ignore[arg-type]
        dev_cmp2 = OptimizerDeviceSpec(topology=topo, p1q=0.001, p2q=0.02, p_ro=0.01, noise_level=2)  # type: ignore[arg-type]
        s_cmp = fixed_hea(n_q, layers, device_edges(topo, n_q), init="hadamard")  # type: ignore[arg-type]
        th = rng.uniform(-math.pi, math.pi, size=s_cmp.n_params())
        psi0 = initial_state(s_cmp)
        p1 = NoisyEngineWrapper(FastSimEngine(n_q), dev_cmp1).probs(s_cmp, th, psi0)
        # Level-2 DensityMatrixReference executes prep H gates + ansatz ops for identical comparison
        prep_h = initial_state_ops("hadamard", n_q)
        routed_full = route_sequence(n_q, prep_h + [op for op in s_cmp.ops], dev_cmp2, theta=th)
        psi_zero = np.zeros(1 << n_q, dtype=np.complex128); psi_zero[0] = 1.0
        p2_phys = DensityMatrixReference(n_q, dev_cmp2).probs_from_ops(routed_full.routed_ops, psi_zero)
        p2 = np.transpose(p2_phys.reshape((2,) * n_q), axes=list(routed_full.pi)).reshape(-1)
        tv = 0.5 * float(np.sum(np.abs(p1 - p2)))
        tv_list.append(tv)
        if n_q == 4:
            dp_feas_list.append(abs(float(np.sum(p1[feas_mask4])) - float(np.sum(p2[feas_mask4]))))
    assert len(tv_list) == 50 and all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in tv_list)
    mean_tv = float(np.mean(tv_list))
    max_tv = float(np.max(tv_list))
    mean_dp = float(np.mean(dp_feas_list)) if dp_feas_list else 0.0
    _append_phase5_finding_once(
        "l1_vs_l2_50_case",
        f"- **Level-1 vs Level-2 50-case validation (`n in {{4, 6}}`, `p1q=0.001, p2q=0.02, p_ro=0.01`):** "
        f"mean TV = `{mean_tv:.4f}`, max TV = `{max_tv:.4f}`, mean |Δp_alloc_feas| (`n=4`) = `{mean_dp:.4f}` (expected discrepancy recorded per §14.7).",
    )


def _append_phase5_finding_once(marker: str, line: str) -> None:
    path = REPO_ROOT / "docs" / "FINDINGS.md"
    txt = path.read_text(encoding="utf-8")
    header = "## Phase 5: Quantum Simulation, Policy A Routing & Track-A Measurements (2026-12-16)"
    tag = f"<!-- {marker} -->"
    if tag in txt:
        return
    if header not in txt:
        txt = txt.rstrip() + f"\n\n{header}\n\n"
    txt = txt.rstrip() + f"\n{line} {tag}\n"
    path.write_text(txt, encoding="utf-8")


# ---------------------------------------------------------------------------
# Gate 5 Tests #14 - #17: Sampling, Decoder, Ranking, solve_round Fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.gate5
def test_sampling_ranking_decoder_and_solve_round_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify rank_candidates ordering, decode_bits agreement, and all solve_round quantum_first branches."""
    qp = _make_simple_qubo(n_jobs=2, n_opts=2, cap=1, allow_defer=True)
    # Test empty samples and malformed inputs
    assert rank_candidates(np.zeros((0, qp.n), dtype=np.uint8), qp) == []
    with pytest.raises(ContractError):
        rank_candidates(np.zeros((4, qp.n + 1), dtype=np.uint8), qp)
    with pytest.raises(ContractError):
        rank_candidates(np.array([[2] + [0] * (qp.n - 1)], dtype=np.int64), qp)
    with pytest.raises(ContractError):
        decode_bits(np.zeros(qp.n, dtype=bool), qp)

    # Check decode_bits == check_allocation across all 2^n states, and rank_candidates priority
    bm = bits_matrix(qp.n)
    cands = rank_candidates(bm, qp, top_k=64)
    assert len(cands) == 1 << qp.n
    seen_infeas = False
    for idx, c in enumerate(cands):
        al = decode_bits(c.bits, qp)
        assert al.feasible == c.feasible
        if al.feasible:
            assert not seen_infeas
            assert al.objective == c.objective
        else:
            seen_infeas = True
            assert c.objective is None
        if idx > 0 and cands[idx - 1].feasible and c.feasible:
            assert cands[idx - 1].objective <= c.objective + 1e-12  # type: ignore[operator]
    bf = best_feasible(cands)
    assert bf is not None and bf.feasible

    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    inst = qp.instance

    # 1. Accepted VQE route (NONE)
    sol_ok = solve_round(inst, "quantum_first", 0, cfg, controller=None, rng=make_rng(1))
    assert sol_ok.allocation.feasible and sol_ok.n_qubits == qp.n
    assert sol_ok.n_circuit_evals <= cfg.budgets[0].max_evals
    assert sol_ok.quantum_candidate_feasible is not None

    # 2. QUALITY_GUARD triggers greedy fallback
    def _poor_cand(cands_in: list[Any]) -> Any:
        for cc in cands_in:
            if cc.feasible:
                return type("CandProxy", (), {"bits": cc.bits, "objective": float(cc.objective) + 100.0})()
        return None

    monkeypatch.setattr("qrapid.solvers.fallback.best_feasible", _poor_cand)
    sol_qg = solve_round(inst, "quantum_first", 0, cfg, controller=None, rng=make_rng(2), quality_guard_tau=0.05)
    assert sol_qg.fallback_reason == FallbackReason.QUALITY_GUARD.value
    assert sol_qg.solver_used in ("greedy", "defer_all")
    assert sol_qg.quantum_candidate_feasible is True

    # 3. NO_FEASIBLE_CANDIDATE when best_feasible returns None without timeout
    monkeypatch.setattr("qrapid.solvers.fallback.best_feasible", lambda _c: None)
    sol_nofeas = solve_round(inst, "quantum_first", 0, cfg, controller=None, rng=make_rng(3))
    assert sol_nofeas.fallback_reason == FallbackReason.NO_FEASIBLE_CANDIDATE.value
    assert sol_nofeas.solver_used == "cpsat"
    assert sol_nofeas.quantum_candidate_feasible is False

    # 4. VQE_TIMEOUT when run_vqe returns timed_out=True and best_feasible is None
    monkeypatch.setattr(
        "qrapid.solvers.fallback.run_vqe",
        lambda qp_in, spec_in, eng_in, vcfg_in, rng_in, theta0=None: VQEResult(
            theta=np.zeros(spec_in.n_params()),
            energy_trace=[1.0],
            best_energy=1.0,
            best_energy_norm=0.5,
            probs=np.full(1 << qp_in.n, 1.0 / (1 << qp_in.n)),
            samples=np.zeros((16, qp_in.n), dtype=np.uint8),
            n_evals=1,
            laptop_wall_s=0.01,
            converged=False,
            timed_out=True,
            p_alloc_feas=0.0,
            p_qubo_consistent=0.0,
            spec=spec_in,
            counts={"n_1q": 6, "n_2q": 4, "depth": 2},
        ),
    )
    sol_to = solve_round(inst, "quantum_first", 0, cfg, controller=None, rng=make_rng(4))
    assert sol_to.fallback_reason == FallbackReason.VQE_TIMEOUT.value
    assert sol_to.solver_used == "cpsat"

    # 5. VQE_EXCEPTION when run_vqe raises RuntimeError
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr("qrapid.solvers.fallback.run_vqe", _boom)
    sol_exc = solve_round(inst, "quantum_first", 0, cfg, controller=None, rng=make_rng(5))
    assert sol_exc.fallback_reason == FallbackReason.VQE_EXCEPTION.value
    assert sol_exc.solver_used == "cpsat"
    assert sol_exc.allocation.feasible


# ---------------------------------------------------------------------------
# Gate 5 Tests #18 - #20: Memory/Qubit Caps, Track A Determinism, Static Audit
# ---------------------------------------------------------------------------


@pytest.mark.gate5
def test_caps_track_a_determinism_and_phase_isolation(tmp_path: Path) -> None:
    """Verify QUBIT_CAP_HARD/MEM_CEILING_MB enforcement, Track-A suite & leakage locks, and Phase 6-12 isolation."""
    with pytest.raises(QubitBudgetExceeded):
        FastSimEngine(QUBIT_CAP_HARD + 1)
    with pytest.raises(QubitBudgetExceeded):
        PennyLaneEngine(QUBIT_CAP_HARD + 1)
    with pytest.raises(QubitBudgetExceeded):
        # 14 qubits in pennyLane backprop with huge gate count exceeds MEM_CEILING_MB = 512
        PennyLaneEngine(14).value_and_grad(
            AnsatzSpec(14, "zero", tuple(GateOp("RY", (q % 14,), q % 14) for q in range(3000))),
            np.zeros(14),
            np.zeros(1 << 14),
        )

    # Track-A locked test split guard & class structure
    with pytest.raises(ContractError):
        generate_track_a_instance("A1_tiny", "test", 0, base_seed=0, final_unlocked=False)
    for cls in TRACK_A_CLASSES:
        inst, qp = generate_track_a_instance(cls, "val", 0, base_seed=7)
        assert qp.n <= QUBIT_CAP_HARD
        is_feas, _ = check_allocation(inst, [DEFER] * len(inst.jobs))
        assert is_feas is True
    assert generate_track_a_instance("A3_max", "val", 0, base_seed=7)[1].n == 14

    # Track-A deterministic small harness check + provenance files + random_sampling_1x/10x shots
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    rows1, _ = run_track_a_benchmark(
        profile="smoke",
        split="val",
        classes=("A1_tiny", "A4_slack"),
        methods=ALL_TRACK_A_METHODS,
        budget_levels=(0,),
        noise_levels=(0,),
        topology="line",
        instances_per_class=1,
        seed=42,
        out_dir=out1,
        repo_root=REPO_ROOT,
    )
    rows2, _ = run_track_a_benchmark(
        profile="smoke",
        split="val",
        classes=("A1_tiny", "A4_slack"),
        methods=ALL_TRACK_A_METHODS,
        budget_levels=(0,),
        noise_levels=(0,),
        topology="line",
        instances_per_class=1,
        seed=42,
        out_dir=out2,
        repo_root=REPO_ROOT,
    )
    assert len(rows1) == 2 * len(ALL_TRACK_A_METHODS)
    assert (out1 / "summary.json").read_text(encoding="utf-8") == (out2 / "summary.json").read_text(encoding="utf-8")
    assert (out1 / "config_snapshot.yaml").exists() and (out1 / "manifest.json").exists()
    r1x = [r for r in rows1 if r.extra["method"] == "random_sampling_1x"][0]
    r10x = [r for r in rows1 if r.extra["method"] == "random_sampling_10x"][0]
    assert r1x.shots == 512 and r10x.shots == 5120

    # Cross-cutting static AST scan: Phase 5 files must not import Phases 6-12 or global numpy/random state
    forbidden_prefixes = (
        "qrapid.agents.ddqn",
        "qrapid.agents.ppo_train",
        "qrapid.agents.circuit_controller",
        "qrapid.agents.features",
        "qrapid.agents.rewards",
        "qrapid.surrogate",
        "qrapid.raqo",
        "qrapid.api",
        "qrapid.extensions",
        "qrapid.tracking",
    )
    phase5_files = [
        REPO_ROOT / "src" / "qrapid" / "quantum" / f"{m}.py"
        for m in ("ansatz", "engines", "resources", "vqe", "qaoa", "sampling", "decoder")
    ] + [
        REPO_ROOT / "src" / "qrapid" / "envs" / "instance_factory.py",
        REPO_ROOT / "experiments" / "track_a_solver_benchmark.py",
    ]
    for fpath in phase5_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "random"
                    assert not any(alias.name.startswith(fp) for fp in forbidden_prefixes)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "random"
                assert not any(node.module.startswith(fp) for fp in forbidden_prefixes)
            elif isinstance(node, ast.Attribute) and node.attr in ("seed", "rand", "randn", "randint"):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "random":
                    raise AssertionError(f"Global np.random usage in {fpath}")


# ---------------------------------------------------------------------------
# Gate 5 Soft Calibration & Memory Checks
# ---------------------------------------------------------------------------


@pytest.mark.gate5
@pytest.mark.soft
def test_soft_peak_rss_and_runtime_calibration_at_n14() -> None:
    """Measure n=14 peak RSS and per-eval runtime vs Phase 0 calibration.json; log to docs/FINDINGS.md."""
    cal = json.loads((REPO_ROOT / "calibration.json").read_text(encoding="utf-8"))
    ref_ms = float(cal["timing"]["14"]["numpy_fastsim_style"]["mean_eval_ms"])
    est_mb = memory_estimate_mb(14, 24, "numpy")

    spec14 = fixed_hea(14, 2, device_edges("line", 14), init="hadamard")
    eng14 = FastSimEngine(14)
    theta14 = make_rng(14).uniform(-1.0, 1.0, size=spec14.n_params())
    init14 = initial_state(spec14)
    _ = eng14.probs(spec14, theta14, init14)

    rss_before = peak_rss_mb()
    t0 = time.perf_counter()
    for _ in range(30):
        _ = eng14.probs(spec14, theta14, init14)
    ms_per_eval = ((time.perf_counter() - t0) / 30.0) * 1000.0
    rss_after = peak_rss_mb()

    _append_phase5_finding_once(
        "n14_soft_calib",
        f"- **Gate 5 `n=14` calibration check (`FastSimEngine`):** measured `{ms_per_eval:.3f} ms/eval` "
        f"(Phase 0 ref `{ref_ms:.3f} ms/eval`, ratio `{ms_per_eval / max(1e-6, ref_ms):.2f}x`), "
        f"process peak RSS `{rss_after:.2f} MiB` (est delta `{est_mb:.2f} MiB`, delta observed `{rss_after - rss_before:.2f} MiB`, ceiling `{MEM_CEILING_MB} MiB`).",
    )
    assert rss_after <= 1.25 * est_mb + rss_before + 32.0
    assert ms_per_eval <= max(5.0, 4.0 * ref_ms)
