"""Parameterized quantum circuit contracts, topologies, and initial states (§14.7, ADR-0004)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as np

from qrapid.core.constants import QUBIT_CAP_HARD
from qrapid.core.errors import ContractError, QubitBudgetExceeded

if TYPE_CHECKING:
    from qrapid.quantum.qubo import QuboProblem

GateKind = Literal["RX", "RY", "RZ", "CNOT", "CZ", "CRY"]
InitKind = Literal["zero", "hadamard", "onehot_w"]
TopologyName = Literal["all_to_all", "line", "ring", "grid", "heavy_hex_like"]

ConcreteOp = tuple[str, tuple[int, ...], float | None]

_VALID_1Q_GATES: frozenset[str] = frozenset({"RX", "RY", "RZ"})
_VALID_2Q_GATES: frozenset[str] = frozenset({"CNOT", "CZ", "CRY"})
_VALID_GATE_KINDS: frozenset[str] = _VALID_1Q_GATES | _VALID_2Q_GATES
_VALID_INIT_KINDS: frozenset[str] = frozenset({"zero", "hadamard", "onehot_w"})
_VALID_TOPOLOGIES: frozenset[str] = frozenset({"all_to_all", "line", "ring", "grid", "heavy_hex_like"})


def _validate_int_non_bool(value: Any, *, name: str, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ContractError(f"{name} must be a non-bool integer, got {value!r}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ContractError(f"{name} must be >= {min_value}, got {out}")
    return out


def _validate_prob(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ContractError(f"{name} must be a finite real number in [0, 1], got {value!r}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ContractError(f"{name} overflows float64: {value!r}") from exc
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ContractError(f"{name} must satisfy 0.0 <= {name} <= 1.0, got {out!r}")
    return out


def _extract_job_groups(
    n_qubits: int,
    *,
    qp: QuboProblem | None = None,
    job_groups: Sequence[Sequence[int]] | None = None,
) -> tuple[tuple[int, ...], ...]:
    raw_groups = qp.job_groups if qp is not None else job_groups
    if raw_groups is None:
        raise ContractError("onehot_w requires explicit qp or job_groups")

    seen: set[int] = set()
    groups: list[tuple[int, ...]] = []
    for g_idx, raw_g in enumerate(raw_groups):
        if len(raw_g) == 0:
            raise ContractError(f"job_groups[{g_idx}] must be non-empty")
        g_tuple = tuple(_validate_int_non_bool(q, name=f"job_groups[{g_idx}]", min_value=0) for q in raw_g)
        for q in g_tuple:
            if q >= n_qubits:
                raise ContractError(f"job_groups[{g_idx}] qubit index {q} >= n_qubits={n_qubits}")
            if q in seen:
                raise ContractError(f"Duplicate qubit index {q} across job_groups")
            seen.add(q)
        groups.append(g_tuple)
    return tuple(groups)


def onehot_prep_ops(
    job_groups: Sequence[Sequence[int]],
    n_qubits: int,
) -> list[ConcreteOp]:
    """Build exact primitive {RY, CNOT} W-state preparation ops over disjoint job groups (D4).

    Groups act in parallel on disjoint wires; slack qubits remain in |0>.
    For group size m == 1: RY(pi) (1 1Q, 0 2Q).
    For group size m >= 2: 2*(m - 1) RY gates and (2*m - 3) CNOT gates (verified exact for m >= 1).
    """
    n = _validate_int_non_bool(n_qubits, name="n_qubits", min_value=1)
    groups = _extract_job_groups(n, job_groups=job_groups)
    ops: list[ConcreteOp] = []
    for g in groups:
        m = len(g)
        if m == 1:
            ops.append(("RY", (g[0],), math.pi))
            continue
        alpha0 = 2.0 * math.acos(1.0 / math.sqrt(float(m)))
        ops.append(("RY", (g[0],), math.pi))
        ops.append(("RY", (g[1],), alpha0))
        ops.append(("CNOT", (g[1], g[0]), None))
        for r in range(1, m - 1):
            phi = -math.asin(1.0 / math.sqrt(float(m - r)))
            ops.append(("RY", (g[r + 1],), -phi))
            ops.append(("CNOT", (g[r], g[r + 1]), None))
            ops.append(("RY", (g[r + 1],), phi))
            ops.append(("CNOT", (g[r + 1], g[r]), None))
    return ops


def initial_state_ops(
    init: InitKind,
    n_qubits: int,
    qp: QuboProblem | None = None,
    *,
    job_groups: Sequence[Sequence[int]] | None = None,
) -> list[ConcreteOp]:
    """Return exact logical initial-state preparation operations for init kind."""
    if init not in _VALID_INIT_KINDS:
        raise ContractError(f"Unknown InitKind: {init!r}")
    n = _validate_int_non_bool(n_qubits, name="n_qubits", min_value=1)
    if init == "zero":
        return []
    if init == "hadamard":
        return [("H", (q,), None) for q in range(n)]
    groups = _extract_job_groups(n, qp=qp, job_groups=job_groups)
    return onehot_prep_ops(groups, n)


@dataclass(frozen=True)
class GateOp:
    """Single parameterized or fixed gate operation (§14.7)."""

    kind: GateKind
    wires: tuple[int, ...]
    param_idx: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in _VALID_GATE_KINDS:
            raise ContractError(f"Unknown GateKind: {self.kind!r}")
        if not isinstance(self.wires, tuple):
            object.__setattr__(self, "wires", tuple(self.wires))
        validated_wires = tuple(_validate_int_non_bool(w, name="GateOp.wire", min_value=0) for w in self.wires)
        object.__setattr__(self, "wires", validated_wires)

        if self.kind in _VALID_1Q_GATES:
            if len(validated_wires) != 1:
                raise ContractError(f"1-qubit gate {self.kind} requires 1 wire, got {validated_wires}")
            if self.param_idx is None:
                raise ContractError(f"Parameterized gate {self.kind} requires param_idx")
            idx = _validate_int_non_bool(self.param_idx, name="GateOp.param_idx", min_value=0)
            object.__setattr__(self, "param_idx", idx)
        elif self.kind == "CRY":
            if len(validated_wires) != 2 or validated_wires[0] == validated_wires[1]:
                raise ContractError(f"2-qubit gate CRY requires 2 distinct wires, got {validated_wires}")
            if self.param_idx is None:
                raise ContractError("CRY requires param_idx")
            idx = _validate_int_non_bool(self.param_idx, name="GateOp.param_idx", min_value=0)
            object.__setattr__(self, "param_idx", idx)
        else:
            if len(validated_wires) != 2 or validated_wires[0] == validated_wires[1]:
                raise ContractError(f"2-qubit gate {self.kind} requires 2 distinct wires, got {validated_wires}")
            if self.param_idx is not None:
                raise ContractError(f"Non-parameterized 2-qubit gate {self.kind} cannot have param_idx")

    def to_dict(self) -> dict[str, Any]:
        """Serialize GateOp to a JSON-safe dictionary."""
        return {
            "kind": self.kind,
            "wires": list(self.wires),
            "param_idx": self.param_idx,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> GateOp:
        """Deserialize GateOp from dictionary."""
        if not isinstance(d, dict) or "kind" not in d or "wires" not in d:
            raise ContractError(f"Malformed GateOp dict: {d!r}")
        return GateOp(
            kind=d["kind"],
            wires=tuple(d["wires"]),
            param_idx=d.get("param_idx"),
        )


@dataclass(frozen=True)
class AnsatzSpec:
    """Immutable ansatz architecture specification (§14.7)."""

    n_qubits: int
    init: InitKind
    ops: tuple[GateOp, ...] = ()

    def __post_init__(self) -> None:
        n = _validate_int_non_bool(self.n_qubits, name="AnsatzSpec.n_qubits", min_value=1)
        object.__setattr__(self, "n_qubits", n)
        if self.init not in _VALID_INIT_KINDS:
            raise ContractError(f"Unknown InitKind: {self.init!r}")
        if not isinstance(self.ops, tuple):
            object.__setattr__(self, "ops", tuple(self.ops))
        for op in self.ops:
            if not isinstance(op, GateOp):
                raise ContractError(f"AnsatzSpec.ops elements must be GateOp, got {type(op)!r}")
            if any(w < 0 or w >= n for w in op.wires):
                raise ContractError(f"GateOp wires {op.wires} out of range [0, {n - 1}]")

    def n_params(self) -> int:
        """Return count of parameterized gates in ops (§14.7)."""
        return sum(1 for op in self.ops if op.param_idx is not None)

    def required_theta_len(self) -> int:
        """Return minimum parameter vector length needed by all param_idx references."""
        max_idx = max((op.param_idx for op in self.ops if op.param_idx is not None), default=-1)
        return max_idx + 1

    def depth(self) -> int:
        """Return ASAP qubit layering depth over ops, excluding initial state prep (§14.7)."""
        if not self.ops:
            return 0
        qubit_layer = [0] * self.n_qubits
        for op in self.ops:
            layer = max(qubit_layer[w] for w in op.wires) + 1
            for w in op.wires:
                qubit_layer[w] = layer
        return max(qubit_layer)

    def n_two_qubit(self, qp: QuboProblem | None = None) -> int:
        """Return ideal two-qubit gate count: entanglers in ops + onehot_w prep CNOTs (D4)."""
        body_2q = 0
        for op in self.ops:
            if op.kind in ("CNOT", "CZ"):
                body_2q += 1
            elif op.kind == "CRY":
                body_2q += 2

        init_2q = 0
        if self.init == "onehot_w":
            if qp is None:
                raise ContractError("qp is required by AnsatzSpec.n_two_qubit when init == 'onehot_w'")
            if int(qp.n) != self.n_qubits:
                raise ContractError(f"spec.n_qubits={self.n_qubits} != qp.n={qp.n}")
            groups = _extract_job_groups(self.n_qubits, qp=qp)
            init_2q = sum(2 * len(g) - 3 for g in groups if len(g) >= 2)
        return body_2q + init_2q

    def appended(self, op: GateOp) -> AnsatzSpec:
        """Return new AnsatzSpec with op appended (§14.7)."""
        if not isinstance(op, GateOp):
            raise ContractError(f"Expected GateOp, got {type(op)!r}")
        if any(w < 0 or w >= self.n_qubits for w in op.wires):
            raise ContractError(f"GateOp wires {op.wires} out of range [0, {self.n_qubits - 1}]")
        return AnsatzSpec(n_qubits=self.n_qubits, init=self.init, ops=self.ops + (op,))

    def to_dict(self) -> dict[str, Any]:
        """Serialize AnsatzSpec to JSON-safe dictionary (§14.7)."""
        return {
            "n_qubits": self.n_qubits,
            "init": self.init,
            "ops": [op.to_dict() for op in self.ops],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> AnsatzSpec:
        """Deserialize AnsatzSpec from dictionary (§14.7)."""
        if not isinstance(d, dict) or "n_qubits" not in d or "init" not in d:
            raise ContractError(f"Malformed AnsatzSpec dict: {d!r}")
        ops = tuple(GateOp.from_dict(item) for item in d.get("ops", ()))
        return AnsatzSpec(n_qubits=d["n_qubits"], init=d["init"], ops=ops)


def initial_state(spec: AnsatzSpec, qp: QuboProblem | None = None) -> np.ndarray:
    """Construct exact normalized (2**n,) complex128 initial statevector (§14.7)."""
    if not isinstance(spec, AnsatzSpec):
        raise ContractError(f"Expected AnsatzSpec, got {type(spec)!r}")
    n = spec.n_qubits
    if n > QUBIT_CAP_HARD:
        raise QubitBudgetExceeded(n, QUBIT_CAP_HARD)
    dim = 1 << n

    if spec.init == "zero":
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0 + 0.0j
        return psi

    if spec.init == "hadamard":
        return np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=np.complex128)

    if qp is None:
        raise ContractError("QuboProblem qp is required to construct 'onehot_w' initial_state")
    if int(qp.n) != n:
        raise ContractError(f"spec.n_qubits={n} != qp.n={qp.n}")

    groups = _extract_job_groups(n, qp=qp)
    if not groups:
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0 + 0.0j
        return psi

    # Product of uniform one-hot superpositions over each job group; slack qubits stay 0
    group_masks: list[list[int]] = [[1 << (n - 1 - q) for q in g] for g in groups]
    amp = 1.0
    for g in groups:
        amp /= math.sqrt(float(len(g)))

    indices = [0]
    for masks in group_masks:
        indices = [idx | m for idx in indices for m in masks]

    psi = np.zeros(dim, dtype=np.complex128)
    psi[indices] = amp + 0.0j
    return psi


def fixed_hea(
    n: int,
    layers: int,
    edges: Sequence[tuple[int, int]],
    init: InitKind = "hadamard",
) -> AnsatzSpec:
    """Build hardware-efficient ansatz: per layer RY(0..n-1) then CZ over sorted edges (§14.7)."""
    n_q = _validate_int_non_bool(n, name="n", min_value=1)
    n_layers = _validate_int_non_bool(layers, name="layers", min_value=0)
    if n_q > QUBIT_CAP_HARD:
        raise QubitBudgetExceeded(n_q, QUBIT_CAP_HARD)

    norm_edges: list[tuple[int, int]] = []
    seen_edges: set[tuple[int, int]] = set()
    for raw_edge in edges:
        if len(raw_edge) != 2:
            raise ContractError(f"Edge must be a 2-tuple, got {raw_edge!r}")
        a = _validate_int_non_bool(raw_edge[0], name="edge[0]", min_value=0)
        b = _validate_int_non_bool(raw_edge[1], name="edge[1]", min_value=0)
        if a >= n_q or b >= n_q or a == b:
            raise ContractError(f"Invalid edge ({a}, {b}) for n={n_q}")
        e = (a, b) if a < b else (b, a)
        if e not in seen_edges:
            seen_edges.add(e)
            norm_edges.append(e)
    sorted_edges = sorted(norm_edges)

    ops: list[GateOp] = []
    p_idx = 0
    for _ in range(n_layers):
        for q in range(n_q):
            ops.append(GateOp(kind="RY", wires=(q,), param_idx=p_idx))
            p_idx += 1
        for u, v in sorted_edges:
            ops.append(GateOp(kind="CZ", wires=(u, v), param_idx=None))
    return AnsatzSpec(n_qubits=n_q, init=init, ops=tuple(ops))


def device_edges(topology: TopologyName, n: int) -> list[tuple[int, int]]:
    """Return sorted undirected device coupling edges (u < v); synthetic heavy_hex_like enforces deg <= 3 (D3)."""
    n_q = _validate_int_non_bool(n, name="n", min_value=1)
    if topology not in _VALID_TOPOLOGIES:
        raise ContractError(f"Unknown topology: {topology!r}")
    if n_q == 1:
        return []
    if topology == "all_to_all":
        return [(u, v) for u in range(n_q) for v in range(u + 1, n_q)]
    if topology == "line":
        return [(q, q + 1) for q in range(n_q - 1)]
    if topology == "ring":
        edges = [(q, q + 1) for q in range(n_q - 1)]
        if n_q >= 3:
            edges.append((0, n_q - 1))
        return sorted(edges)
    if topology == "grid":
        rows = math.isqrt(n_q)
        cols = math.ceil(n_q / rows)
        edges_g: list[tuple[int, int]] = []
        for q in range(n_q):
            r, c = divmod(q, cols)
            if c + 1 < cols and q + 1 < n_q:
                edges_g.append((q, q + 1))
            if r + 1 < rows and q + cols < n_q:
                edges_g.append((q, q + cols))
        return sorted(edges_g)

    # heavy_hex_like: backbone path (q, q+1) + disjoint bridges (8k, 8k+4) and (8k+2, 8k+6) => max degree <= 3
    edges_h: list[tuple[int, int]] = [(q, q + 1) for q in range(n_q - 1)]
    k = 0
    while 8 * k + 4 < n_q:
        edges_h.append((8 * k, 8 * k + 4))
        if 8 * k + 6 < n_q:
            edges_h.append((8 * k + 2, 8 * k + 6))
        k += 1
    return sorted(edges_h)


@dataclass(frozen=True)
class OptimizerDeviceSpec:
    """Quantum optimizer hardware topology and Level-0/1/2 synthetic noise spec (§8.3, §14.7)."""

    topology: TopologyName = "ring"
    p1q: float = 0.0
    p2q: float = 0.0
    p_ro: float = 0.0
    native_2q: Literal["cz", "cx", "ecr"] = "cz"
    noise_level: Literal[0, 1, 2] = 0
    provenance: str = "synthetic"

    def __post_init__(self) -> None:
        if self.topology not in _VALID_TOPOLOGIES:
            raise ContractError(f"Unknown OptimizerDeviceSpec topology: {self.topology!r}")
        p1 = _validate_prob(self.p1q, name="OptimizerDeviceSpec.p1q")
        p2 = _validate_prob(self.p2q, name="OptimizerDeviceSpec.p2q")
        pro = _validate_prob(self.p_ro, name="OptimizerDeviceSpec.p_ro")
        object.__setattr__(self, "p1q", p1)
        object.__setattr__(self, "p2q", p2)
        object.__setattr__(self, "p_ro", pro)
        if self.native_2q not in ("cz", "cx", "ecr"):
            raise ContractError(f"Unknown native_2q: {self.native_2q!r}")
        if isinstance(self.noise_level, bool) or self.noise_level not in (0, 1, 2):
            raise ContractError(f"noise_level must be 0, 1, or 2, got {self.noise_level!r}")
