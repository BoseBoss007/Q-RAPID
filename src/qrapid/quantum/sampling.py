"""Finite-shot bitstring sampling, Policy A unpermutation, and candidate ranking (§14.8, ADR-0004)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from qrapid.core.errors import ContractError
from qrapid.quantum.ansatz import _validate_int_non_bool
from qrapid.quantum.decoder import decode_bits
from qrapid.quantum.qubo import QuboProblem, bits_matrix


@dataclass
class Candidate:
    """Aggregated sampled bitstring candidate with decoded feasibility and energy (§14.8)."""

    bits: np.ndarray
    count: int
    qubo_energy: float
    feasible: bool
    consistent: bool
    objective: float | None


def unpermute_samples(samples_phys: np.ndarray, pi: Sequence[int]) -> np.ndarray:
    """Decode measured physical wire bitstrings into logical variable order via Policy A pi."""
    arr = np.asarray(samples_phys)
    if arr.ndim != 2:
        raise ContractError(f"Expected 2D samples array, got shape {arr.shape}")
    n = arr.shape[1]
    if len(pi) != n or sorted(int(x) for x in pi) != list(range(n)):
        raise ContractError(f"pi must be a permutation of 0..{n - 1}, got {pi!r}")
    return np.ascontiguousarray(arr[:, [int(x) for x in pi]])


def sample_bitstrings(
    probs: np.ndarray,
    n: int,
    shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample (shots, n) uint8 bitstrings in MSB-first order from discrete probability distribution."""
    n_q = _validate_int_non_bool(n, name="n", min_value=0)
    n_shots = _validate_int_non_bool(shots, name="shots", min_value=0)
    if not isinstance(rng, np.random.Generator):
        raise ContractError(f"Expected np.random.Generator, got {type(rng)!r}")

    p = np.asarray(probs, dtype=np.float64)
    if p.shape != (1 << n_q,):
        raise ContractError(f"Expected probs shape ({1 << n_q},), got {p.shape}")
    if not np.all(np.isfinite(p)) or np.any(p < -1e-14):
        raise ContractError("probs must be finite and non-negative")
    p = np.maximum(p, 0.0)
    total = float(np.sum(p))
    if total <= 0.0 or abs(total - 1.0) > 1e-6:
        raise ContractError(f"probs must sum to 1.0, got {total!r}")
    p = p / total

    if n_shots == 0 or n_q == 0:
        return np.zeros((n_shots, n_q), dtype=np.uint8)

    bm = bits_matrix(n_q)
    indices = rng.choice(1 << n_q, size=n_shots, replace=True, p=p)
    return np.ascontiguousarray(bm[indices], dtype=np.uint8)


def _slack_consistent(bits_arr: np.ndarray, qp: QuboProblem) -> bool:
    cap_modes: dict[int, str] = qp.penalties.get("capacity_mode_by_backend", {})
    slack_backends = [j for j, mode in cap_modes.items() if mode == "slack"]
    if not slack_backends:
        return True

    g_to_l = {int(g): l_idx for l_idx, g in enumerate(qp.instance.backend_idx)}
    used = {j: 0 for j in slack_backends}
    slack_val = {j: 0 for j in slack_backends}
    for k, ref in enumerate(qp.var_index):
        b_val = int(bits_arr[k])
        if b_val == 0:
            continue
        if ref.kind == "x":
            if ref.opt is None or ref.opt < 0 or ref.job is None:
                continue
            local_j = g_to_l[int(qp.instance.options[ref.job][ref.opt].backend_idx)]
            if local_j in used:
                used[local_j] += int(qp.instance.demand[ref.job])
        else:
            if ref.backend is None or ref.bit is None:
                continue
            j = int(ref.backend)
            if j in slack_val:
                slack_val[j] += 1 << int(ref.bit)

    return all(used[j] + slack_val[j] == int(qp.instance.capacity[j]) for j in slack_backends)


def rank_candidates(
    samples: np.ndarray,
    qp: QuboProblem,
    top_k: int = 64,
) -> list[Candidate]:
    """Aggregate, decode, and rank sampled bitstrings per V2 §14.8.

    Order: feasible first (ascending raw objective, ties broken by descending count then bits),
    then infeasible candidates (ascending QUBO energy, ties by descending count then bits).
    """
    if not isinstance(qp, QuboProblem):
        raise ContractError(f"Expected QuboProblem, got {type(qp)!r}")
    k_top = _validate_int_non_bool(top_k, name="top_k", min_value=0)
    raw = np.asarray(samples)
    if raw.ndim != 2 or raw.shape[1] != qp.n:
        raise ContractError(f"Expected samples shape (S, {qp.n}), got {raw.shape}")
    if raw.shape[0] == 0 or k_top == 0:
        return []

    if raw.size > 0:
        if raw.dtype == np.bool_:
            raise ContractError("samples must use integer/binary 0 or 1, not bool")
        if np.issubdtype(raw.dtype, np.integer):
            if not np.all((raw == 0) | (raw == 1)):
                raise ContractError("samples integer entries must be binary (0 or 1)")
        elif np.issubdtype(raw.dtype, np.floating):
            if not np.all(np.isfinite(raw)) or not np.all((raw == 0.0) | (raw == 1.0)):
                raise ContractError("samples float entries must be exact binary (0.0 or 1.0)")
        else:
            raise ContractError(f"Unsupported samples dtype: {raw.dtype!r}")

    samples_u8 = raw.astype(np.uint8)
    uniq_rows, counts = np.unique(samples_u8, axis=0, return_counts=True)

    candidates: list[Candidate] = []
    for row, cnt in zip(uniq_rows, counts):
        x_f = row.astype(np.float64)
        e_qubo = float(qp.offset) + float(x_f @ qp.Q @ x_f)
        alloc = decode_bits(row, qp)
        consistent = bool(alloc.feasible and _slack_consistent(row, qp))
        candidates.append(
            Candidate(
                bits=row.copy(),
                count=int(cnt),
                qubo_energy=e_qubo,
                feasible=bool(alloc.feasible),
                consistent=consistent,
                objective=float(alloc.objective) if alloc.feasible else None,
            )
        )

    candidates.sort(
        key=lambda c: (
            0 if c.feasible else 1,
            float(c.objective) if c.feasible and c.objective is not None else float(c.qubo_energy),
            -int(c.count),
            tuple(int(b) for b in c.bits.tolist()),
        )
    )
    return candidates[:k_top]


def best_feasible(cands: list[Candidate]) -> Candidate | None:
    """Return highest-ranked feasible Candidate or None (§14.8)."""
    for c in cands:
        if c.feasible:
            return c
    return None
