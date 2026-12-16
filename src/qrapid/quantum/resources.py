"""Policy A dynamic routing, initial-state & circuit gate accounting, and QAOA layer builder (§14.7, ADR-0004)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence

from qrapid.core.errors import ContractError
from qrapid.quantum.ansatz import (
    AnsatzSpec,
    ConcreteOp,
    GateOp,
    InitKind,
    OptimizerDeviceSpec,
    _extract_job_groups,
    _validate_int_non_bool,
    device_edges,
    initial_state_ops,
)
from qrapid.quantum.ising import IsingProblem

if TYPE_CHECKING:
    from qrapid.quantum.qubo import QuboProblem

_SINGLE_QUBIT_KINDS: frozenset[str] = frozenset({"H", "RX", "RY", "RZ"})
_TWO_QUBIT_KINDS: frozenset[str] = frozenset({"CNOT", "CZ", "CRY"})


@dataclass(frozen=True)
class RoutedSequence:
    """Result of Policy A dynamic logical-to-physical routing over an operation sequence."""

    routed_ops: tuple[ConcreteOp, ...]
    pi: tuple[int, ...]
    inv_pi: tuple[int, ...]
    routing_swaps: int
    n_1q: int
    ideal_n_2q: int
    n_2q: int
    depth: int


def asap_depth(n_qubits: int, ops_wires: Sequence[tuple[int, ...]]) -> int:
    """Compute ASAP circuit depth over n_qubits from an ordered sequence of physical wire tuples."""
    n = _validate_int_non_bool(n_qubits, name="n_qubits", min_value=1)
    if not ops_wires:
        return 0
    layers = [0] * n
    for wires in ops_wires:
        nxt = max(layers[w] for w in wires) + 1
        for w in wires:
            layers[w] = nxt
    return max(layers)


def _bfs_shortest_path(n: int, edges: Sequence[tuple[int, int]], src: int, dst: int) -> list[int]:
    """Return unique lexicographically smallest unweighted shortest path from src to dst."""
    if src == dst:
        return [src]
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for lst in adj:
        lst.sort()

    parent: dict[int, int | None] = {src: None}
    q: deque[int] = deque([src])
    while q:
        cur = q.popleft()
        if cur == dst:
            break
        for nxt in adj[cur]:
            if nxt not in parent:
                parent[nxt] = cur
                q.append(nxt)
    if dst not in parent:
        raise ContractError(f"Disconnected device topology: no path from {src} to {dst}")

    rev_path: list[int] = []
    cur_node: int | None = dst
    while cur_node is not None:
        rev_path.append(cur_node)
        cur_node = parent[cur_node]
    rev_path.reverse()
    return rev_path


def _normalize_op_entry(
    op: ConcreteOp | GateOp,
    theta: Sequence[float] | None = None,
) -> tuple[str, tuple[int, ...], float | None]:
    if isinstance(op, GateOp):
        arg: float | None = None
        if op.param_idx is not None:
            if theta is not None:
                if op.param_idx >= len(theta):
                    raise ContractError(f"param_idx={op.param_idx} >= len(theta)={len(theta)}")
                arg = float(theta[op.param_idx])
            else:
                arg = 0.0
        return (op.kind, op.wires, arg)
    if isinstance(op, tuple) and len(op) == 3:
        kind, wires, angle = op
        return (str(kind), tuple(int(w) for w in wires), None if angle is None else float(angle))
    raise ContractError(f"Unsupported operation entry for routing: {op!r}")


def route_sequence(
    n_qubits: int,
    logical_ops: Sequence[ConcreteOp | GateOp],
    device: OptimizerDeviceSpec | None = None,
    *,
    init_pi: Sequence[int] | None = None,
    theta: Sequence[float] | None = None,
) -> RoutedSequence:
    """Route a logical gate sequence under Policy A Dynamic Logical-to-Physical Mapping (ADR-0004).

    Policy A invariants:
      - Maintains bidirectional pi[logical] -> physical and inv_pi[physical] -> logical.
      - Uses ascending-neighbor BFS on device_edges(device.topology, n_qubits) to pick the
        unique lexicographically smallest shortest path when distance >= 2 (all_to_all and
        device=None always have distance 1 with 0 routing swaps).
      - Updates pi and inv_pi immediately after every SWAP and decomposes each SWAP into
        exactly three physical CNOT gates: CNOT(a, b), CNOT(b, a), CNOT(a, b).
      - Never restores mapping automatically; output bits decode via b_log[q] = b_phys[pi[q]].
    """
    n = _validate_int_non_bool(n_qubits, name="n_qubits", min_value=1)
    if device is not None and not isinstance(device, OptimizerDeviceSpec):
        raise ContractError(f"Expected OptimizerDeviceSpec or None, got {type(device)!r}")

    if init_pi is None:
        pi = list(range(n))
        inv_pi = list(range(n))
    else:
        if len(init_pi) != n:
            raise ContractError(f"init_pi length {len(init_pi)} != n_qubits={n}")
        pi = [_validate_int_non_bool(x, name="init_pi", min_value=0) for x in init_pi]
        if sorted(pi) != list(range(n)):
            raise ContractError(f"init_pi must be a permutation of 0..{n - 1}, got {init_pi!r}")
        inv_pi = [0] * n
        for l_idx, p_idx in enumerate(pi):
            inv_pi[p_idx] = l_idx

    all_to_all = device is None or device.topology == "all_to_all"
    edges = [] if all_to_all else device_edges(device.topology, n)

    routed_ops: list[ConcreteOp] = []
    routing_swaps = 0
    n_1q = 0
    ideal_n_2q = 0
    phys_n_2q = 0

    for raw_op in logical_ops:
        kind, wires, arg = _normalize_op_entry(raw_op, theta=theta)
        if any(w < 0 or w >= n for w in wires):
            raise ContractError(f"Logical wires {wires} out of range [0, {n - 1}]")

        if len(wires) == 1:
            if kind not in _SINGLE_QUBIT_KINDS:
                raise ContractError(f"Unknown 1-qubit gate kind: {kind!r}")
            phys_w = (pi[wires[0]],)
            routed_ops.append((kind, phys_w, arg))
            n_1q += 1
        elif len(wires) == 2:
            if kind not in _TWO_QUBIT_KINDS:
                raise ContractError(f"Unknown 2-qubit gate kind: {kind!r}")
            u, v = wires
            if u == v:
                raise ContractError(f"2-qubit gate {kind} requires distinct wires, got {wires}")
            pu, pv = pi[u], pi[v]
            if not all_to_all:
                path = _bfs_shortest_path(n, edges, pu, pv)
                for j in range(len(path) - 2):
                    a, b = path[j], path[j + 1]
                    routed_ops.append(("CNOT", (a, b), None))
                    routed_ops.append(("CNOT", (b, a), None))
                    routed_ops.append(("CNOT", (a, b), None))
                    routing_swaps += 1
                    phys_n_2q += 3
                    la, lb = inv_pi[a], inv_pi[b]
                    pi[la], pi[lb] = b, a
                    inv_pi[a], inv_pi[b] = lb, la

            phys_pair = (pi[u], pi[v])
            routed_ops.append((kind, phys_pair, arg))
            logical_2q_cost = 2 if kind == "CRY" else 1
            ideal_n_2q += logical_2q_cost
            phys_n_2q += logical_2q_cost
        else:
            raise ContractError(f"Unsupported wire arity {len(wires)} for gate {kind!r}")

    depth = asap_depth(n, [w for _, w, _ in routed_ops])
    return RoutedSequence(
        routed_ops=tuple(routed_ops),
        pi=tuple(pi),
        inv_pi=tuple(inv_pi),
        routing_swaps=routing_swaps,
        n_1q=n_1q,
        ideal_n_2q=ideal_n_2q,
        n_2q=phys_n_2q,
        depth=depth,
    )


def initial_state_counts(
    init: InitKind,
    n_qubits: int,
    device: OptimizerDeviceSpec | None = None,
    *,
    qp: QuboProblem | None = None,
    job_groups: Sequence[Sequence[int]] | None = None,
) -> dict[str, int]:
    """Return initial-state preparation gate counts under Policy A routing (D4)."""
    prep_ops = initial_state_ops(init, n_qubits, qp=qp, job_groups=job_groups)
    routed = route_sequence(n_qubits, prep_ops, device)
    return {
        "init_n_1q": int(routed.n_1q),
        "init_ideal_n_2q": int(routed.ideal_n_2q),
        "init_routing_swaps": int(routed.routing_swaps),
        "init_n_2q": int(routed.n_2q),
        "init_depth": int(routed.depth),
    }


def circuit_counts(
    spec: AnsatzSpec,
    qp: QuboProblem | None = None,
    *,
    device: OptimizerDeviceSpec | None = None,
) -> dict[str, Any]:
    """Return separated preparation, ansatz body, and exact routed total counts (D4, D6-L2)."""
    if not isinstance(spec, AnsatzSpec):
        raise ContractError(f"Expected AnsatzSpec, got {type(spec)!r}")
    if qp is not None and int(qp.n) != spec.n_qubits:
        raise ContractError(f"spec.n_qubits={spec.n_qubits} != qp.n={qp.n}")

    prep_ops = initial_state_ops(spec.init, spec.n_qubits, qp=qp)
    routed_init = route_sequence(spec.n_qubits, prep_ops, device)
    routed_body = route_sequence(spec.n_qubits, spec.ops, device, init_pi=routed_init.pi)
    total_depth = asap_depth(spec.n_qubits, [w for _, w, _ in (routed_init.routed_ops + routed_body.routed_ops)])

    return {
        "init_n_1q": int(routed_init.n_1q),
        "init_ideal_n_2q": int(routed_init.ideal_n_2q),
        "init_routing_swaps": int(routed_init.routing_swaps),
        "init_n_2q": int(routed_init.n_2q),
        "init_depth": int(routed_init.depth),
        "ansatz_n_1q": int(routed_body.n_1q),
        "ansatz_ideal_n_2q": int(routed_body.ideal_n_2q),
        "ansatz_routing_swaps": int(routed_body.routing_swaps),
        "ansatz_n_2q": int(routed_body.n_2q),
        "ansatz_depth": int(spec.depth()),
        "n_1q": int(routed_init.n_1q + routed_body.n_1q),
        "ideal_n_2q": int(routed_init.ideal_n_2q + routed_body.ideal_n_2q),
        "routing_swaps": int(routed_init.routing_swaps + routed_body.routing_swaps),
        "n_2q": int(routed_init.n_2q + routed_body.n_2q),
        "depth": int(total_depth),
        "pi_final": list(routed_body.pi),
    }


def _xy_pairs_for_groups(groups: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for g in groups:
        m = len(g)
        if m == 1:
            continue
        if m == 2:
            pairs.append((int(g[0]), int(g[1])))
        else:
            for idx in range(m):
                pairs.append((int(g[idx]), int(g[(idx + 1) % m])))
    return pairs


def qaoa_logical_ops(
    ip: IsingProblem,
    p: int,
    mixer: Literal["x", "xy"] = "x",
    *,
    qp: QuboProblem | None = None,
    job_groups: Sequence[Sequence[int]] | None = None,
    gammas: Sequence[float] | None = None,
    betas: Sequence[float] | None = None,
) -> tuple[list[ConcreteOp], list[ConcreteOp]]:
    """Construct exact logical QAOA initial-prep ops and p-layer cost+mixer ops (§14.7, D4)."""
    if not isinstance(ip, IsingProblem):
        raise ContractError(f"Expected IsingProblem, got {type(ip)!r}")
    p_val = _validate_int_non_bool(p, name="p", min_value=1)
    if mixer not in ("x", "xy"):
        raise ContractError(f"Unknown QAOA mixer: {mixer!r}")
    n = int(ip.n)
    if n < 1:
        raise ContractError(f"QAOA requires n >= 1, got {n}")

    g_vals = [1.0] * p_val if gammas is None else [float(x) for x in gammas]
    b_vals = [1.0] * p_val if betas is None else [float(x) for x in betas]
    if len(g_vals) != p_val or len(b_vals) != p_val:
        raise ContractError(f"Expected p={p_val} gammas and betas, got ({len(g_vals)}, {len(b_vals)})")

    if mixer == "x":
        prep_ops = initial_state_ops("hadamard", n)
        xy_pairs: list[tuple[int, int]] = []
    else:
        groups = _extract_job_groups(n, qp=qp, job_groups=job_groups)
        prep_ops = initial_state_ops("onehot_w", n, job_groups=groups)
        xy_pairs = _xy_pairs_for_groups(groups)

    nonzero_h = [(k, float(ip.h[k])) for k in range(n) if float(ip.h[k]) != 0.0]
    nonzero_j = [
        (k, l_idx, float(ip.J[k, l_idx]))
        for k in range(n)
        for l_idx in range(k + 1, n)
        if float(ip.J[k, l_idx]) != 0.0
    ]

    layer_ops: list[ConcreteOp] = []
    for layer_idx in range(p_val):
        gk = g_vals[layer_idx]
        bk = b_vals[layer_idx]
        for k, hk in nonzero_h:
            layer_ops.append(("RZ", (k,), 2.0 * gk * hk))
        for k, l_idx, jkl in nonzero_j:
            layer_ops.append(("CNOT", (k, l_idx), None))
            layer_ops.append(("RZ", (l_idx,), 2.0 * gk * jkl))
            layer_ops.append(("CNOT", (k, l_idx), None))
        if mixer == "x":
            for k in range(n):
                layer_ops.append(("RX", (k,), 2.0 * bk))
        else:
            half_pi = 0.5 * math.pi
            for a, b in xy_pairs:
                layer_ops.append(("RX", (a,), -half_pi))
                layer_ops.append(("RX", (b,), -half_pi))
                layer_ops.append(("CNOT", (a, b), None))
                layer_ops.append(("RX", (a,), bk))
                layer_ops.append(("RZ", (b,), bk))
                layer_ops.append(("CNOT", (a, b), None))
                layer_ops.append(("RX", (a,), half_pi))
                layer_ops.append(("RX", (b,), half_pi))

    return prep_ops, layer_ops


def qaoa_gate_counts(
    ip: IsingProblem,
    p: int,
    device: OptimizerDeviceSpec,
    mixer: Literal["x", "xy"] = "x",
    *,
    qp: QuboProblem | None = None,
    job_groups: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Return exact Policy A routed QAOA preparation, layer, and total gate counts (§14.7, D4)."""
    if not isinstance(device, OptimizerDeviceSpec):
        raise ContractError(f"Expected OptimizerDeviceSpec, got {type(device)!r}")
    prep_ops, layer_ops = qaoa_logical_ops(ip, p, mixer, qp=qp, job_groups=job_groups)
    n = int(ip.n)

    routed_init = route_sequence(n, prep_ops, device)
    routed_layers = route_sequence(n, layer_ops, device, init_pi=routed_init.pi)
    total_depth = asap_depth(n, [w for _, w, _ in (routed_init.routed_ops + routed_layers.routed_ops)])

    return {
        "init_n_1q": int(routed_init.n_1q),
        "init_ideal_n_2q": int(routed_init.ideal_n_2q),
        "init_routing_swaps": int(routed_init.routing_swaps),
        "init_n_2q": int(routed_init.n_2q),
        "init_depth": int(routed_init.depth),
        "layers_n_1q": int(routed_layers.n_1q),
        "layers_ideal_n_2q": int(routed_layers.ideal_n_2q),
        "layers_routing_swaps": int(routed_layers.routing_swaps),
        "layers_n_2q": int(routed_layers.n_2q),
        "n_1q": int(routed_init.n_1q + routed_layers.n_1q),
        "ideal_n_2q": int(routed_init.ideal_n_2q + routed_layers.ideal_n_2q),
        "routing_swaps": int(routed_init.routing_swaps + routed_layers.routing_swaps),
        "n_2q": int(routed_init.n_2q + routed_layers.n_2q),
        "depth": int(total_depth),
        "pi_final": list(routed_layers.pi),
    }
