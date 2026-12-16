"""QAOA solver (X and XY mixers), Policy A routed gate counts, and Level-1 noise parity (§5.8, §14.8, ADR-0004)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from qrapid.core.constants import QUBIT_CAP_HARD, assert_memory_ok
from qrapid.core.errors import ContractError, QubitBudgetExceeded
from qrapid.quantum.ansatz import AnsatzSpec, OptimizerDeviceSpec, _validate_int_non_bool, initial_state
from qrapid.quantum.engines import _apply_1q_sv, _normalize_probs, _rx_matrix, apply_level1_noise
from qrapid.quantum.ising import IsingProblem, ising_energies, qubo_to_ising
from qrapid.quantum.qubo import QuboProblem
from qrapid.quantum.resources import _xy_pairs_for_groups, qaoa_gate_counts
from qrapid.quantum.sampling import sample_bitstrings
from qrapid.quantum.vqe import VQEConfig, _init_theta, _validate_vqe_cfg, normalize_energy, run_optimization_loop


@dataclass
class QAOAResult:
    """Dedicated QAOA optimization result sharing all 13 non-spec fields of VQEResult (D1, ADR-0004)."""

    theta: np.ndarray
    energy_trace: list[float]
    best_energy: float
    best_energy_norm: float
    probs: np.ndarray
    samples: np.ndarray
    n_evals: int
    laptop_wall_s: float
    converged: bool
    timed_out: bool
    p_alloc_feas: float
    p_qubo_consistent: float
    counts: dict[str, Any]
    p: int
    mixer: Literal["x", "xy"]
    device: OptimizerDeviceSpec
    spec: AnsatzSpec | None = None


def _apply_xy_pair(psi: np.ndarray, a: int, b: int, beta: float, n: int) -> np.ndarray:
    """Apply exact exp(-i * beta * (X_a X_b + Y_a Y_b) / 2) in computational tensor axes."""
    if abs(beta) == 0.0:
        return psi
    c = math.cos(beta)
    neg_i_s = complex(0.0, -math.sin(beta))
    t = psi.reshape((2,) * n).copy()
    s01: list[slice | int] = [slice(None)] * n
    s10: list[slice | int] = [slice(None)] * n
    s01[a] = 0
    s01[b] = 1
    s10[a] = 1
    s10[b] = 0
    v01 = t[tuple(s01)].copy()
    v10 = t[tuple(s10)].copy()
    t[tuple(s01)] = c * v01 + neg_i_s * v10
    t[tuple(s10)] = neg_i_s * v01 + c * v10
    return t.reshape(-1)


def qaoa_probabilities(
    ip: IsingProblem,
    p: int,
    theta: np.ndarray,
    init_state_vec: np.ndarray,
    device: OptimizerDeviceSpec,
    mixer: Literal["x", "xy"] = "x",
    *,
    qp: QuboProblem | None = None,
    counts: dict[str, Any] | None = None,
    _e_cost_no_offset: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate QAOA probabilities via O(2**n) phase updates + Policy A Level-1 noise (§14.7, §14.8)."""
    n = int(ip.n)
    p_layers = _validate_int_non_bool(p, name="p", min_value=1)
    if mixer not in ("x", "xy"):
        raise ContractError(f"Unknown QAOA mixer: {mixer!r}")
    if len(theta) != 2 * p_layers:
        raise ContractError(f"QAOA expected {2 * p_layers} parameters (gammas, betas), got {len(theta)}")

    gammas = theta[:p_layers]
    betas = theta[p_layers:]
    e_cost = _e_cost_no_offset if _e_cost_no_offset is not None else (ising_energies(ip) - float(ip.offset))

    xy_pairs: list[tuple[int, int]] = []
    if mixer == "xy":
        if qp is None:
            raise ContractError("qp is required for QAOA XY mixer probabilities")
        xy_pairs = _xy_pairs_for_groups(qp.job_groups)

    psi = np.array(init_state_vec, dtype=np.complex128, copy=True)
    for layer_idx in range(p_layers):
        gk = float(gammas[layer_idx])
        bk = float(betas[layer_idx])
        if gk != 0.0:
            psi = psi * np.exp(-1j * gk * e_cost)
        if mixer == "x":
            if bk != 0.0:
                rx_m = _rx_matrix(2.0 * bk)
                for q in range(n):
                    psi = _apply_1q_sv(psi, rx_m, q, n)
        else:
            for a, b in xy_pairs:
                psi = _apply_xy_pair(psi, a, b, bk, n)

    p_ideal = _normalize_probs(np.abs(psi) ** 2)
    if device.noise_level == 0:
        return p_ideal
    if device.noise_level == 2:
        raise ContractError("run_qaoa supports noise_level 0 or 1; use DensityMatrixReference for level 2")

    q_counts = counts if counts is not None else qaoa_gate_counts(ip, p_layers, device, mixer, qp=qp)
    return apply_level1_noise(p_ideal, n, int(q_counts["n_1q"]), int(q_counts["n_2q"]), device)


def run_qaoa(
    qp: QuboProblem,
    p: int,
    cfg: VQEConfig,
    rng: np.random.Generator,
    device: OptimizerDeviceSpec,
    mixer: Literal["x", "xy"] = "x",
) -> QAOAResult:
    """Optimize p-layer QAOA (X or XY mixer) on QuboProblem using fast NumPy statevector + Policy A counts (§14.8, D1)."""
    if not isinstance(qp, QuboProblem):
        raise ContractError(f"Expected QuboProblem, got {type(qp)!r}")
    p_layers = _validate_int_non_bool(p, name="p", min_value=1)
    if not isinstance(device, OptimizerDeviceSpec):
        raise ContractError(f"Expected OptimizerDeviceSpec, got {type(device)!r}")
    if not isinstance(rng, np.random.Generator):
        raise ContractError(f"Expected np.random.Generator, got {type(rng)!r}")
    if mixer not in ("x", "xy"):
        raise ContractError(f"Unknown QAOA mixer: {mixer!r}")
    _validate_vqe_cfg(cfg)

    if cfg.optimizer == "adam":
        raise ContractError("QAOA uses derivative-free COBYLA or SPSA; Adam is restricted to PennyLaneEngine VQE (D2)")

    n = int(qp.n)
    if n < 1:
        raise ContractError(f"QAOA requires n >= 1, got {n}")
    if n > QUBIT_CAP_HARD:
        raise QubitBudgetExceeded(n, QUBIT_CAP_HARD)

    ip = qubo_to_ising(qp)
    counts = qaoa_gate_counts(ip, p_layers, device, mixer, qp=qp)
    assert_memory_ok(n, int(counts["n_1q"]) + int(counts["n_2q"]), "numpy")

    init_kind: Literal["hadamard", "onehot_w"] = "hadamard" if mixer == "x" else "onehot_w"
    dummy_spec = AnsatzSpec(n_qubits=n, init=init_kind, ops=())
    init_sv = initial_state(dummy_spec, qp)

    e_diag = qp.energies()
    e_cost_no_offset = ising_energies(ip) - float(ip.offset)
    theta_init = _init_theta(2 * p_layers, cfg, rng)

    best_theta, energy_trace, best_probs, n_evals, wall_s, converged, timed_out = run_optimization_loop(
        theta_init=theta_init,
        e_diag=e_diag,
        e_lb=float(qp.e_lb),
        e_ub=float(qp.e_ub),
        cfg=cfg,
        rng=rng,
        prob_fn=lambda vec: qaoa_probabilities(
            ip,
            p_layers,
            vec,
            init_sv,
            device,
            mixer,
            qp=qp,
            counts=counts,
            _e_cost_no_offset=e_cost_no_offset,
        ),
    )

    best_energy = float(np.dot(best_probs, e_diag))
    best_energy_norm = normalize_energy(best_energy, float(qp.e_lb), float(qp.e_ub))
    feas_mask = qp.feasible_mask()
    cons_mask = qp.consistent_mask()
    p_alloc_feas = float(np.sum(best_probs[feas_mask]))
    p_qubo_consistent = float(np.sum(best_probs[cons_mask]))
    samples = sample_bitstrings(best_probs, n, int(cfg.shots_final), rng)

    return QAOAResult(
        theta=best_theta,
        energy_trace=energy_trace,
        best_energy=best_energy,
        best_energy_norm=best_energy_norm,
        probs=best_probs,
        samples=samples,
        n_evals=n_evals,
        laptop_wall_s=wall_s,
        converged=converged,
        timed_out=timed_out,
        p_alloc_feas=p_alloc_feas,
        p_qubo_consistent=p_qubo_consistent,
        counts=counts,
        p=p_layers,
        mixer=mixer,
        device=device,
        spec=None,
    )
