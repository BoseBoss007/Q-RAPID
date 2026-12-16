"""Ising Hamiltonian mapping and energy/Pauli export under x = (1 - Z)/2 (§5.7, §9.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qrapid.core.errors import ContractError
from qrapid.quantum.qubo import QuboProblem, _validate_finite_real, bits_matrix


@dataclass
class IsingProblem:
    """Diagonal Ising problem H_P = sum_k h_k Z_k + sum_{k<l} J_kl Z_k Z_l + offset * I (§9.2)."""

    n: int
    h: np.ndarray
    J: np.ndarray
    offset: float
    scale: float


def qubo_to_ising(qp: QuboProblem) -> IsingProblem:
    """Convert upper-triangular QUBO E(x) = x^T Q x + offset via x = (1 - Z)/2 (§9.2)."""
    n = int(qp.n)
    Q_raw = np.asarray(qp.Q)
    if Q_raw.shape != (n, n):
        raise ContractError(f"Q shape {Q_raw.shape} != ({n}, {n})")
    if Q_raw.size > 0 and (
        Q_raw.dtype == np.bool_
        or not (np.issubdtype(Q_raw.dtype, np.integer) or np.issubdtype(Q_raw.dtype, np.floating))
    ):
        raise ContractError(f"QUBO matrix Q must have real numeric dtype, got {Q_raw.dtype!r}")
    try:
        Q = Q_raw.astype(np.float64)
    except OverflowError as exc:
        raise ContractError("QUBO matrix Q overflows float64") from exc
    if not np.all(np.isfinite(Q)):
        raise ContractError("QUBO matrix Q must contain finite values")
    _validate_finite_real(qp.offset, name="QuboProblem.offset")
    if n > 1 and np.any(np.abs(np.tril(Q, k=-1)) > 1e-12):
        raise ContractError("QUBO matrix Q must be upper-triangular (non-zero lower-triangular entries detected)")

    a = np.diag(Q)
    upper = np.triu(Q, k=1)
    b_sym = upper + upper.T

    h = (-0.5 * a - 0.25 * np.sum(b_sym, axis=1)).astype(np.float64)
    J = (0.25 * upper).astype(np.float64)
    offset = float(qp.offset + 0.5 * np.sum(a) + 0.25 * np.sum(upper))

    max_h = float(np.max(np.abs(h))) if n > 0 else 0.0
    max_j = float(np.max(np.abs(J))) if n > 1 else 0.0
    scale = max(1e-12, max(max_h, max_j))
    return IsingProblem(n=n, h=h, J=J, offset=offset, scale=float(scale))


def ising_energies(ip: IsingProblem) -> np.ndarray:
    """Evaluate (2**n,) float64 Ising eigenvalues for all basis states with z = 1 - 2x (§9.2)."""
    n = int(ip.n)
    if n == 0:
        return np.array([float(ip.offset)], dtype=np.float64)
    bits = bits_matrix(n).astype(np.float64)
    z = 1.0 - 2.0 * bits
    e = float(ip.offset) + (z @ ip.h) + np.sum((z @ ip.J) * z, axis=1)
    return np.asarray(e, dtype=np.float64)


def pauli_terms(ip: IsingProblem) -> tuple[list[float], list[list[int]]]:
    """Export non-zero Z, ZZ, and identity terms as (coeffs, wire_lists) for qml.Hamiltonian (§9.2)."""
    n = int(ip.n)
    coeffs: list[float] = []
    wires: list[list[int]] = []

    for k in range(n):
        c = float(ip.h[k])
        if c != 0.0:
            coeffs.append(c)
            wires.append([k])

    for k in range(n):
        for l in range(k + 1, n):
            c = float(ip.J[k, l])
            if c != 0.0:
                coeffs.append(c)
                wires.append([k, l])

    if float(ip.offset) != 0.0:
        coeffs.append(float(ip.offset))
        wires.append([])

    return coeffs, wires
