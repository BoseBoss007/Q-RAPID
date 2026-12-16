"""Execution-noise, drift, fidelity, and uncertainty helpers (§5.2, §8.1–§8.2)."""

from __future__ import annotations

import math

import numpy as np

from qrapid.core.errors import ContractError
from qrapid.core.types import BackendSpec, Topology

VALID_PROVENANCE: frozenset[str] = frozenset({"synthetic", "literature_derived", "measured"})
REQUIRED_PROVENANCE_KEYS: tuple[str, ...] = ("p1q", "p2q", "p_ro", "drift", "queue", "timing", "pricing")


def validate_provenance(spec: BackendSpec) -> None:
    """Verify every noise/queue/timing/pricing parameter carries valid provenance (§8.1)."""
    if not spec.provenance:
        raise ContractError(f"Backend {spec.name!r} has empty provenance map.")
    for key in REQUIRED_PROVENANCE_KEYS:
        val = spec.provenance.get(key)
        if val not in VALID_PROVENANCE:
            raise ContractError(
                f"Backend {spec.name!r} provenance[{key!r}]={val!r} invalid; expected one of {sorted(VALID_PROVENANCE)}."
            )
    for key, val in spec.provenance.items():
        if val not in VALID_PROVENANCE:
            raise ContractError(
                f"Backend {spec.name!r} provenance[{key!r}]={val!r} invalid; expected one of {sorted(VALID_PROVENANCE)}."
            )


def normal_cdf(x: float) -> float:
    """Standard normal CDF Phi(x)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def topology_edge_count(topology: Topology, n_qubits: int) -> int:
    """Return deterministic edge count |E_j| for a backend topology on n_qubits nodes."""
    if n_qubits <= 1:
        return 0
    if topology == "all_to_all":
        return n_qubits * (n_qubits - 1) // 2
    if topology == "line":
        return n_qubits - 1
    if topology == "ring":
        return n_qubits if n_qubits >= 3 else n_qubits - 1
    if topology == "grid":
        rows = math.isqrt(n_qubits)
        cols = math.ceil(n_qubits / rows)
        edges = 0
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if idx >= n_qubits:
                    continue
                if c + 1 < cols and idx + 1 < n_qubits:
                    edges += 1
                if r + 1 < rows and idx + cols < n_qubits:
                    edges += 1
        return edges
    if topology == "heavy_hex_like":
        # Deterministic degree-<=3 heavy-hex-style graph: backbone path + sparse bridges every 4 nodes
        edges = n_qubits - 1
        for i in range(0, n_qubits - 4, 4):
            edges += 1
        return min(edges, n_qubits * (n_qubits - 1) // 2)
    raise ContractError(f"Unknown topology: {topology!r}")


def routing_overhead(topology: Topology, n_job: int, n_backend: int, kappa_r: float = 1.5) -> float:
    """Heuristic routing-overhead multiplier rho_j = 1 + kappa_r * (1 - d_j) * (n_job / N_backend) (§8.2)."""
    if n_backend <= 1:
        return 1.0
    max_edges = n_backend * (n_backend - 1) / 2.0
    d_j = min(1.0, topology_edge_count(topology, n_backend) / max_edges)
    return 1.0 + kappa_r * (1.0 - d_j) * (float(n_job) / float(n_backend))


def gate_set_factor(spec: BackendSpec, needs_decomposition: bool = False) -> float:
    """Return gate-set multiplier kappa_g (1.0 native, 1.5 if decomposition needed) (§8.2)."""
    if needs_decomposition:
        return 1.5
    if spec.kind in ("sim", "classical") or spec.native_2q in ("cz", "ecr", "cx"):
        return 1.0
    return 1.5


def circuit_fidelity(
    *,
    n_qubits: int,
    n_1q: int,
    n_2q: int,
    depth: int,
    p1q: float,
    p2q: float,
    p_ro: float,
    rho: float,
    kappa_g: float = 1.0,
    max_depth: int | None = None,
) -> float:
    """Product-of-survival circuit fidelity (§8.2):
    f = (1 - p1q)^{n_1q} * (1 - p2q)^{kappa_g * rho * n_2q} * (1 - p_ro)^{n_qubits} * D(depth).
    """
    if max_depth is not None and depth > max_depth:
        return 0.0
    t1 = (1.0 - min(max(p1q, 0.0), 1.0)) ** max(0, n_1q)
    t2 = (1.0 - min(max(p2q, 0.0), 1.0)) ** max(0.0, kappa_g * rho * float(n_2q))
    t3 = (1.0 - min(max(p_ro, 0.0), 1.0)) ** max(0, n_qubits)
    return float(min(1.0, max(0.0, t1 * t2 * t3)))


def fidelity_sigma_delta_method(
    *,
    n_qubits: int,
    n_1q: int,
    n_2q: int,
    depth: int,
    p1q: float,
    p2q: float,
    p_ro: float,
    rho: float,
    kappa_g: float,
    err_rel_sigma: float,
    max_depth: int | None = None,
) -> float:
    """Delta-method standard deviation sigma_f from monitor error-rate uncertainty (§5.2)."""
    if err_rel_sigma <= 0.0 or (p1q <= 0.0 and p2q <= 0.0 and p_ro <= 0.0):
        return 0.0
    f_hat = circuit_fidelity(
        n_qubits=n_qubits,
        n_1q=n_1q,
        n_2q=n_2q,
        depth=depth,
        p1q=p1q,
        p2q=p2q,
        p_ro=p_ro,
        rho=rho,
        kappa_g=kappa_g,
        max_depth=max_depth,
    )
    if f_hat <= 0.0:
        return 0.0

    sig_1 = err_rel_sigma * p1q
    sig_2 = err_rel_sigma * p2q
    sig_r = err_rel_sigma * p_ro

    df_dp1 = -f_hat * float(n_1q) / max(1e-12, 1.0 - p1q)
    df_dp2 = -f_hat * (kappa_g * rho * float(n_2q)) / max(1e-12, 1.0 - p2q)
    df_dpr = -f_hat * float(n_qubits) / max(1e-12, 1.0 - p_ro)

    var_f = (df_dp1 * sig_1) ** 2 + (df_dp2 * sig_2) ** 2 + (df_dpr * sig_r) ** 2
    return float(math.sqrt(max(0.0, var_f)))


def step_ou_drift(
    p_curr: float,
    p_base: float,
    theta: float,
    sigma: float,
    z_normal: float,
    tick_in_cycle: int,
    recal_period: int,
    degrad_mult: float = 1.0,
    sawtooth_rate: float = 0.005,
) -> float:
    """Step log-error rate via OU drift + upward sawtooth with periodic recalibration reset (§8.2)."""
    if p_base <= 0.0:
        return 0.0
    target = min(0.5, max(1e-9, p_base * degrad_mult))
    if recal_period > 0 and tick_in_cycle % recal_period == 0:
        return float(target)
    ln_p = math.log(max(1e-12, p_curr))
    ln_target = math.log(target)
    ln_next = ln_p - theta * (ln_p - ln_target) + sigma * z_normal + sawtooth_rate
    ln_next = min(-0.01, max(-25.0, ln_next))
    return float(math.exp(ln_next))


def sample_realised_fidelity(f_true: float, shots: int, rng: np.random.Generator) -> float:
    """Draw finite-shot realised fidelity ~ Binomial(shots, f_true) / shots (§8.2)."""
    p = float(np.clip(f_true, 0.0, 1.0))
    n_shots = max(1, int(shots))
    return float(rng.binomial(n_shots, p) / n_shots)
