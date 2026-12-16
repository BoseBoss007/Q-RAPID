"""Statevector, PennyLane parity/backprop, Level-1 noise, and Level-2 density-matrix engines (§8.3, §14.7, ADR-0004)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Protocol, Sequence

import numpy as np

from qrapid.core.constants import QUBIT_CAP_HARD, assert_memory_ok
from qrapid.core.errors import ContractError, QubitBudgetExceeded
from qrapid.quantum.ansatz import (
    AnsatzSpec,
    ConcreteOp,
    OptimizerDeviceSpec,
    _validate_int_non_bool,
    initial_state,
)
from qrapid.quantum.resources import circuit_counts, route_sequence

if TYPE_CHECKING:
    from qrapid.quantum.qubo import QuboProblem

_DENSITY_MATRIX_CAP: int = 8
_H_MAT = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)


def _rx_matrix(theta: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def _ry_matrix(theta: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz_matrix(theta: float) -> np.ndarray:
    half = 0.5 * theta
    return np.array(
        [[complex(math.cos(half), -math.sin(half)), 0.0j], [0.0j, complex(math.cos(half), math.sin(half))]],
        dtype=np.complex128,
    )


def _validate_theta(spec: AnsatzSpec, theta: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(theta)
    if arr.ndim != 1:
        raise ContractError(f"Expected 1D theta vector, got shape {arr.shape}")
    if arr.size > 0 and (
        arr.dtype == np.bool_
        or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating))
    ):
        raise ContractError(f"theta must have real numeric dtype, got {arr.dtype!r}")
    theta_f = arr.astype(np.float64)
    if not np.all(np.isfinite(theta_f)):
        raise ContractError("theta must contain finite values only")
    req_len = spec.required_theta_len()
    if len(theta_f) < req_len:
        raise ContractError(f"theta length {len(theta_f)} < required {req_len}")
    return theta_f


def _validate_init_state(n: int, init_state: np.ndarray) -> np.ndarray:
    arr = np.asarray(init_state)
    expected = (1 << n,)
    if arr.shape != expected:
        raise ContractError(f"Expected init_state shape {expected}, got {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer)
        or np.issubdtype(arr.dtype, np.floating)
        or np.issubdtype(arr.dtype, np.complexfloating)
    ):
        raise ContractError(f"Unsupported init_state dtype: {arr.dtype!r}")
    psi = arr.astype(np.complex128, copy=True)
    if not np.all(np.isfinite(psi)):
        raise ContractError("init_state contains non-finite values")
    norm = float(np.sum(np.abs(psi) ** 2))
    if abs(norm - 1.0) > 1e-10:
        raise ContractError(f"init_state must have unit norm, got {norm!r}")
    return psi


def _apply_1q_sv(psi: np.ndarray, mat: np.ndarray, wire: int, n: int) -> np.ndarray:
    t = psi.reshape((2,) * n)
    t = np.moveaxis(np.tensordot(mat, t, axes=([1], [wire])), 0, wire)
    return np.ascontiguousarray(t).reshape(-1)


def _apply_cnot_sv(psi: np.ndarray, ctrl: int, tgt: int, n: int) -> np.ndarray:
    t = psi.reshape((2,) * n).copy()
    s0: list[slice | int] = [slice(None)] * n
    s1: list[slice | int] = [slice(None)] * n
    s0[ctrl] = 1
    s0[tgt] = 0
    s1[ctrl] = 1
    s1[tgt] = 1
    tmp = t[tuple(s0)].copy()
    t[tuple(s0)] = t[tuple(s1)]
    t[tuple(s1)] = tmp
    return t.reshape(-1)


def _apply_cz_sv(psi: np.ndarray, a: int, b: int, n: int) -> np.ndarray:
    t = psi.reshape((2,) * n).copy()
    s11: list[slice | int] = [slice(None)] * n
    s11[a] = 1
    s11[b] = 1
    t[tuple(s11)] *= -1.0
    return t.reshape(-1)


def execute_concrete_ops(
    n: int,
    concrete_ops: Sequence[ConcreteOp],
    init_state: np.ndarray,
) -> np.ndarray:
    """Execute concrete fixed-angle operations in MSB-first complex128 statevector representation."""
    n_q = _validate_int_non_bool(n, name="n", min_value=1)
    if n_q > QUBIT_CAP_HARD:
        raise QubitBudgetExceeded(n_q, QUBIT_CAP_HARD)
    assert_memory_ok(n_q, len(concrete_ops), "numpy")
    psi = _validate_init_state(n_q, init_state)

    for kind, wires, angle in concrete_ops:
        if any(w < 0 or w >= n_q for w in wires):
            raise ContractError(f"Gate wires {wires} out of range [0, {n_q - 1}]")
        if kind == "CRY":
            raise ContractError("CRY gate execution is forbidden before Phase 11 Extension E1 (D4)")
        if kind in ("H", "RX", "RY", "RZ"):
            if len(wires) != 1:
                raise ContractError(f"1-qubit gate {kind} requires 1 wire, got {wires}")
            if kind == "H":
                psi = _apply_1q_sv(psi, _H_MAT, wires[0], n_q)
            elif kind == "RX":
                if angle is None or not math.isfinite(float(angle)):
                    raise ContractError(f"RX requires finite angle, got {angle!r}")
                psi = _apply_1q_sv(psi, _rx_matrix(float(angle)), wires[0], n_q)
            elif kind == "RY":
                if angle is None or not math.isfinite(float(angle)):
                    raise ContractError(f"RY requires finite angle, got {angle!r}")
                psi = _apply_1q_sv(psi, _ry_matrix(float(angle)), wires[0], n_q)
            else:
                if angle is None or not math.isfinite(float(angle)):
                    raise ContractError(f"RZ requires finite angle, got {angle!r}")
                psi = _apply_1q_sv(psi, _rz_matrix(float(angle)), wires[0], n_q)
        elif kind in ("CNOT", "CZ"):
            if len(wires) != 2 or wires[0] == wires[1]:
                raise ContractError(f"2-qubit gate {kind} requires 2 distinct wires, got {wires}")
            if kind == "CNOT":
                psi = _apply_cnot_sv(psi, wires[0], wires[1], n_q)
            else:
                psi = _apply_cz_sv(psi, wires[0], wires[1], n_q)
        else:
            raise ContractError(f"Unsupported gate kind for execution: {kind!r}")

    return np.asarray(psi, dtype=np.complex128)


def unpermute_statevector(psi_phys: np.ndarray, pi: Sequence[int], n: int) -> np.ndarray:
    """Reorder physical wire statevector back to logical wire order using Policy A permutation pi."""
    n_q = _validate_int_non_bool(n, name="n", min_value=1)
    if len(pi) != n_q or sorted(pi) != list(range(n_q)):
        raise ContractError(f"pi must be a permutation of 0..{n_q - 1}, got {pi!r}")
    psi = np.asarray(psi_phys, dtype=np.complex128)
    if psi.shape != (1 << n_q,):
        raise ContractError(f"Expected statevector shape ({1 << n_q},), got {psi.shape}")
    return np.ascontiguousarray(np.transpose(psi.reshape((2,) * n_q), axes=list(pi))).reshape(-1)


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    p = np.where((p < 0.0) & (p > -1e-14), 0.0, p)
    total = float(np.sum(p))
    if not math.isfinite(total) or abs(total - 1.0) > 1e-9:
        raise ContractError(f"Probability vector sum {total!r} deviates from 1.0")
    return np.asarray(p / total, dtype=np.float64)


class Engine(Protocol):
    """Quantum statevector/probability engine protocol (§14.7)."""

    name: str

    def probs(self, spec: AnsatzSpec, theta: np.ndarray, init_state: np.ndarray) -> np.ndarray:
        """Return (2**n,) float64 probabilities in MSB-first basis order."""
        ...


class FastSimEngine:
    """NumPy tensordot reference-speed statevector simulator (§14.7)."""

    def __init__(self, n: int) -> None:
        self.n = _validate_int_non_bool(n, name="FastSimEngine.n", min_value=1)
        if self.n > QUBIT_CAP_HARD:
            raise QubitBudgetExceeded(self.n, QUBIT_CAP_HARD)
        self.name = f"fastsim(n={self.n})"

    def statevector(
        self,
        spec: AnsatzSpec,
        theta: np.ndarray,
        init_state: np.ndarray,
    ) -> np.ndarray:
        """Simulate spec with parameters theta from init_state -> (2**n,) complex128."""
        if not isinstance(spec, AnsatzSpec):
            raise ContractError(f"Expected AnsatzSpec, got {type(spec)!r}")
        if spec.n_qubits != self.n:
            raise ContractError(f"spec.n_qubits={spec.n_qubits} != FastSimEngine.n={self.n}")
        theta_f = _validate_theta(spec, theta)
        concrete: list[ConcreteOp] = []
        for op in spec.ops:
            if op.kind == "CRY":
                raise ContractError("CRY gate execution is forbidden before Phase 11 Extension E1 (D4)")
            angle = None if op.param_idx is None else float(theta_f[op.param_idx])
            concrete.append((op.kind, op.wires, angle))
        return execute_concrete_ops(self.n, concrete, init_state)

    def probs(
        self,
        spec: AnsatzSpec,
        theta: np.ndarray,
        init_state: np.ndarray,
    ) -> np.ndarray:
        """Return (2**n,) float64 probabilities."""
        psi = self.statevector(spec, theta, init_state)
        return _normalize_probs(np.abs(psi) ** 2)


class PennyLaneEngine:
    """PennyLane reference simulator and PyTorch-backprop gradient engine (§14.7, ADR-0004)."""

    def __init__(
        self,
        n: int,
        device: Literal["default.qubit", "lightning.qubit"] = "default.qubit",
    ) -> None:
        self.n = _validate_int_non_bool(n, name="PennyLaneEngine.n", min_value=1)
        if self.n > QUBIT_CAP_HARD:
            raise QubitBudgetExceeded(self.n, QUBIT_CAP_HARD)
        if device not in ("default.qubit", "lightning.qubit"):
            raise ContractError(f"Unknown PennyLane device: {device!r}")
        self.device = device
        self.name = f"pennylane({device},n={self.n})"

    def _validate_spec(self, spec: AnsatzSpec) -> None:
        if not isinstance(spec, AnsatzSpec):
            raise ContractError(f"Expected AnsatzSpec, got {type(spec)!r}")
        if spec.n_qubits != self.n:
            raise ContractError(f"spec.n_qubits={spec.n_qubits} != PennyLaneEngine.n={self.n}")
        for op in spec.ops:
            if op.kind == "CRY":
                raise ContractError("CRY gate execution is forbidden before Phase 11 Extension E1 (D4)")

    def probs(
        self,
        spec: AnsatzSpec,
        theta: np.ndarray,
        init_state: np.ndarray,
    ) -> np.ndarray:
        """Compute exact probabilities via qml.StatePrep + gates + qml.probs (§14.7)."""
        import pennylane as qml

        self._validate_spec(spec)
        theta_f = _validate_theta(spec, theta)
        psi0 = _validate_init_state(self.n, init_state)
        mode: Literal["pennylane_adjoint", "numpy"] = "pennylane_adjoint"
        assert_memory_ok(self.n, len(spec.ops), mode)

        dev = qml.device(self.device, wires=self.n)

        @qml.qnode(dev)
        def _circuit(params: np.ndarray) -> np.ndarray:
            qml.StatePrep(psi0, wires=range(self.n))
            for op in spec.ops:
                if op.kind == "RX":
                    qml.RX(params[op.param_idx], wires=op.wires[0])
                elif op.kind == "RY":
                    qml.RY(params[op.param_idx], wires=op.wires[0])
                elif op.kind == "RZ":
                    qml.RZ(params[op.param_idx], wires=op.wires[0])
                elif op.kind == "CNOT":
                    qml.CNOT(wires=list(op.wires))
                elif op.kind == "CZ":
                    qml.CZ(wires=list(op.wires))
            return qml.probs(wires=range(self.n))

        out = _circuit(theta_f)
        return _normalize_probs(np.asarray(out, dtype=np.float64))

    def value_and_grad(
        self,
        spec: AnsatzSpec,
        theta: np.ndarray,
        e_diag: np.ndarray,
        *,
        init_state: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Compute exact E(theta) = probs @ e_diag and dE/dtheta via Torch backprop on default.qubit (D2)."""
        import pennylane as qml
        import torch

        if self.device != "default.qubit":
            raise ContractError(
                f"PennyLaneEngine.value_and_grad requires device='default.qubit', got {self.device!r}"
            )
        self._validate_spec(spec)
        theta_f = _validate_theta(spec, theta)
        e_arr = np.asarray(e_diag, dtype=np.float64)
        if e_arr.shape != (1 << self.n,) or not np.all(np.isfinite(e_arr)):
            raise ContractError(f"Expected finite e_diag shape ({1 << self.n},), got {e_arr.shape}")

        if init_state is None:
            if spec.init == "onehot_w":
                raise ContractError(
                    "PennyLaneEngine.value_and_grad requires explicit init_state when spec.init == 'onehot_w'"
                )
            psi0 = initial_state(spec)
        else:
            psi0 = _validate_init_state(self.n, init_state)

        assert_memory_ok(self.n, max(1, len(spec.ops)), "pennylane_backprop")

        dev = qml.device("default.qubit", wires=self.n)
        psi0_t = torch.tensor(psi0, dtype=torch.complex128)
        e_diag_t = torch.tensor(e_arr, dtype=torch.float64)
        params_t = torch.tensor(theta_f, dtype=torch.float64, requires_grad=True)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _qnode(params: torch.Tensor) -> torch.Tensor:
            qml.StatePrep(psi0_t, wires=range(self.n))
            for op in spec.ops:
                if op.kind == "RX":
                    qml.RX(params[op.param_idx], wires=op.wires[0])
                elif op.kind == "RY":
                    qml.RY(params[op.param_idx], wires=op.wires[0])
                elif op.kind == "RZ":
                    qml.RZ(params[op.param_idx], wires=op.wires[0])
                elif op.kind == "CNOT":
                    qml.CNOT(wires=list(op.wires))
                elif op.kind == "CZ":
                    qml.CZ(wires=list(op.wires))
            return qml.probs(wires=range(self.n))

        probs_t = _qnode(params_t).to(dtype=torch.float64)
        energy_t = torch.dot(probs_t, e_diag_t)
        energy_t.backward()
        grad_np = (
            np.zeros_like(theta_f)
            if params_t.grad is None
            else params_t.grad.detach().cpu().numpy().astype(np.float64)
        )
        return float(energy_t.detach().cpu().item()), grad_np


def _apply_readout_flips(probs: np.ndarray, n: int, p_ro: float) -> np.ndarray:
    if p_ro == 0.0:
        return np.asarray(probs, dtype=np.float64)
    r_mat = np.array([[1.0 - p_ro, p_ro], [p_ro, 1.0 - p_ro]], dtype=np.float64)
    t = np.asarray(probs, dtype=np.float64).reshape((2,) * n)
    for q in range(n):
        t = np.moveaxis(np.tensordot(r_mat, t, axes=([1], [q])), 0, q)
    return _normalize_probs(t.reshape(-1))


def apply_level1_noise(
    p_ideal: np.ndarray,
    n: int,
    n_1q: int,
    n_2q: int,
    device: OptimizerDeviceSpec,
) -> np.ndarray:
    """Apply Level-1 global depolarising + per-qubit readout flip using total gate counts (§8.3, §14.7)."""
    n_q = _validate_int_non_bool(n, name="n", min_value=1)
    c_1q = _validate_int_non_bool(n_1q, name="n_1q", min_value=0)
    c_2q = _validate_int_non_bool(n_2q, name="n_2q", min_value=0)
    if not isinstance(device, OptimizerDeviceSpec):
        raise ContractError(f"Expected OptimizerDeviceSpec, got {type(device)!r}")
    p_in = _normalize_probs(np.asarray(p_ideal, dtype=np.float64))
    if p_in.shape != (1 << n_q,):
        raise ContractError(f"Expected p_ideal shape ({1 << n_q},), got {p_in.shape}")

    lam = ((1.0 - float(device.p1q)) ** c_1q) * ((1.0 - float(device.p2q)) ** c_2q)
    dim = 1 << n_q
    p_depol = lam * p_in + (1.0 - lam) / float(dim)
    return _apply_readout_flips(p_depol, n_q, float(device.p_ro))


class NoisyEngineWrapper:
    """Level-1 noisy engine wrapper preserving Engine.probs(spec, theta, init_state) (§14.7, D2, D6-L1)."""

    def __init__(
        self,
        inner_engine: Engine,
        device: OptimizerDeviceSpec,
        *,
        qp: QuboProblem | None = None,
        init_n_1q: int | None = None,
        init_n_2q: int | None = None,
    ) -> None:
        if not isinstance(device, OptimizerDeviceSpec):
            raise ContractError(f"Expected OptimizerDeviceSpec, got {type(device)!r}")
        if device.noise_level == 2:
            raise ContractError("NoisyEngineWrapper handles noise_level 0 or 1; use DensityMatrixReference for level 2")
        self.inner_engine = inner_engine
        self.device = device
        self.qp = qp
        self.init_n_1q = None if init_n_1q is None else _validate_int_non_bool(init_n_1q, name="init_n_1q", min_value=0)
        self.init_n_2q = None if init_n_2q is None else _validate_int_non_bool(init_n_2q, name="init_n_2q", min_value=0)
        self.name = f"noisy_l{device.noise_level}({getattr(inner_engine, 'name', 'engine')},{device.topology})"

    def probs(self, spec: AnsatzSpec, theta: np.ndarray, init_state: np.ndarray) -> np.ndarray:
        """Compute ideal or Level-1 noisy probabilities with zero double-counting of init gates."""
        p_ideal = self.inner_engine.probs(spec, theta, init_state)
        if self.device.noise_level == 0:
            return _normalize_probs(p_ideal)

        if self.qp is not None or spec.init in ("zero", "hadamard"):
            counts = circuit_counts(spec, self.qp, device=self.device)
            total_1q = int(counts["n_1q"])
            total_2q = int(counts["n_2q"])
        else:
            if self.init_n_1q is None or self.init_n_2q is None:
                raise ContractError(
                    "NoisyEngineWrapper requires qp or explicit (init_n_1q, init_n_2q) when spec.init == 'onehot_w'"
                )
            # D6-L1 resolution: avoid circuit_counts(spec, None) ContractError on onehot_w by routing body ops separately
            body_spec = AnsatzSpec(n_qubits=spec.n_qubits, init="zero", ops=spec.ops)
            body_counts = circuit_counts(body_spec, None, device=self.device)
            total_1q = int(self.init_n_1q) + int(body_counts["ansatz_n_1q"])
            total_2q = int(self.init_n_2q) + int(body_counts["ansatz_n_2q"])

        return apply_level1_noise(p_ideal, spec.n_qubits, total_1q, total_2q, self.device)


def _apply_unitary_rho(rho: np.ndarray, U: np.ndarray, wires: tuple[int, ...], n: int) -> np.ndarray:
    """Apply rho -> U rho U^dagger for a 1-qubit or 2-qubit unitary acting on wires."""
    if len(wires) == 1:
        q = wires[0]
        t = rho.reshape((2,) * (2 * n))
        # Ket index q, bra index n + q
        t = np.moveaxis(np.tensordot(U, t, axes=([1], [q])), 0, q)
        t = np.moveaxis(np.tensordot(U.conj(), t, axes=([1], [n + q])), 0, n + q)
        return np.ascontiguousarray(t).reshape(1 << n, 1 << n)
    raise ContractError("Only 1-qubit unitary tensor helper expected here")


def _apply_cnot_rho(rho: np.ndarray, ctrl: int, tgt: int, n: int) -> np.ndarray:
    dim = 1 << n
    perm = np.arange(dim, dtype=np.int64)
    ctrl_mask = ((perm >> (n - 1 - ctrl)) & 1) == 1
    perm[ctrl_mask] ^= 1 << (n - 1 - tgt)
    return rho[np.ix_(perm, perm)].copy()


def _apply_cz_rho(rho: np.ndarray, a: int, b: int, n: int) -> np.ndarray:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    sign = np.where((((idx >> (n - 1 - a)) & 1) & ((idx >> (n - 1 - b)) & 1)) == 1, -1.0, 1.0)
    return rho * np.outer(sign, sign)


def _depolarise_1q_rho(rho: np.ndarray, q: int, n: int, p1q: float) -> np.ndarray:
    if p1q == 0.0:
        return rho
    # Exact identity: (1/3) sum_{P in X,Y,Z} P rho P = (4/3) (Tr_q(rho) x I_q/2) - (1/3) rho
    t = rho.reshape((2,) * (2 * n))
    tr_q = np.trace(t, axis1=q, axis2=n + q)  # (2,)*(2*(n-1))
    red_shape = (2,) * q + (1,) + (2,) * (n - 1 - q) + (2,) * q + (1,) + (2,) * (n - 1 - q)
    i2 = np.eye(2, dtype=np.complex128).reshape((1,) * q + (2,) + (1,) * (n - 1 - q) + (1,) * q + (2,) + (1,) * (n - 1 - q))
    replaced = (0.5 * tr_q.reshape(red_shape) * i2).reshape(1 << n, 1 << n)
    return (1.0 - (4.0 / 3.0) * p1q) * rho + ((4.0 / 3.0) * p1q) * replaced


def _depolarise_2q_rho(rho: np.ndarray, a: int, b: int, n: int, p2q: float) -> np.ndarray:
    if p2q == 0.0:
        return rho
    # Exact identity: (1/15) sum_{P != II} P rho P = (16/15) (Tr_{a,b}(rho) x I_{ab}/4) - (1/15) rho
    lo, hi = (a, b) if a < b else (b, a)
    t = rho.reshape((2,) * (2 * n))
    # Trace hi first so lo axes remain unchanged
    tr_hi = np.trace(t, axis1=hi, axis2=n + hi)  # remaining axes: n-1 ket, n-1 bra
    tr_ab = np.trace(tr_hi, axis1=lo, axis2=(n - 1) + lo)  # (2,)*(2*(n-2))
    # Re-insert singleton dims at lo then hi (ascending order so indices align cleanly)
    ket_axes = list(tr_ab.shape[: n - 2])
    bra_axes = list(tr_ab.shape[n - 2 :])
    ket_axes.insert(lo, 1)
    ket_axes.insert(hi, 1)
    bra_axes.insert(lo, 1)
    bra_axes.insert(hi, 1)
    tr_expanded = tr_ab.reshape(tuple(ket_axes + bra_axes))

    eye_a_shape = [1] * (2 * n)
    eye_a_shape[lo] = 2
    eye_a_shape[n + lo] = 2
    eye_b_shape = [1] * (2 * n)
    eye_b_shape[hi] = 2
    eye_b_shape[n + hi] = 2
    i2_a = np.eye(2, dtype=np.complex128).reshape(tuple(eye_a_shape))
    i2_b = np.eye(2, dtype=np.complex128).reshape(tuple(eye_b_shape))

    replaced = (0.25 * tr_expanded * i2_a * i2_b).reshape(1 << n, 1 << n)
    return (1.0 - (16.0 / 15.0) * p2q) * rho + ((16.0 / 15.0) * p2q) * replaced


class DensityMatrixReference:
    """Exact Level-2 per-gate depolarising density-matrix simulator for n <= 8 validation (§8.3, §14.7)."""

    def __init__(self, n: int, device: OptimizerDeviceSpec) -> None:
        self.n = _validate_int_non_bool(n, name="DensityMatrixReference.n", min_value=1)
        if self.n > _DENSITY_MATRIX_CAP:
            raise QubitBudgetExceeded(self.n, _DENSITY_MATRIX_CAP)
        if not isinstance(device, OptimizerDeviceSpec):
            raise ContractError(f"Expected OptimizerDeviceSpec, got {type(device)!r}")
        self.device = device
        self.name = f"density_matrix(n={self.n},{device.topology})"

    def probs_from_ops(self, concrete_ops: Sequence[ConcreteOp], init_state: np.ndarray) -> np.ndarray:
        """Evolve density matrix over concrete routed operations and return readout-noisy probabilities."""
        psi0 = _validate_init_state(self.n, init_state)
        rho = np.outer(psi0, psi0.conj()).astype(np.complex128)
        p1q = float(self.device.p1q)
        p2q = float(self.device.p2q)

        for kind, wires, angle in concrete_ops:
            if any(w < 0 or w >= self.n for w in wires):
                raise ContractError(f"Gate wires {wires} out of range [0, {self.n - 1}]")
            if kind == "CRY":
                raise ContractError("CRY gate execution is forbidden before Phase 11 Extension E1 (D4)")
            if kind == "H":
                rho = _apply_unitary_rho(rho, _H_MAT, wires, self.n)
                rho = _depolarise_1q_rho(rho, wires[0], self.n, p1q)
            elif kind == "RX":
                rho = _apply_unitary_rho(rho, _rx_matrix(float(angle)), wires, self.n)
                rho = _depolarise_1q_rho(rho, wires[0], self.n, p1q)
            elif kind == "RY":
                rho = _apply_unitary_rho(rho, _ry_matrix(float(angle)), wires, self.n)
                rho = _depolarise_1q_rho(rho, wires[0], self.n, p1q)
            elif kind == "RZ":
                rho = _apply_unitary_rho(rho, _rz_matrix(float(angle)), wires, self.n)
                rho = _depolarise_1q_rho(rho, wires[0], self.n, p1q)
            elif kind == "CNOT":
                rho = _apply_cnot_rho(rho, wires[0], wires[1], self.n)
                rho = _depolarise_2q_rho(rho, wires[0], wires[1], self.n, p2q)
            elif kind == "CZ":
                rho = _apply_cz_rho(rho, wires[0], wires[1], self.n)
                rho = _depolarise_2q_rho(rho, wires[0], wires[1], self.n, p2q)
            else:
                raise ContractError(f"Unsupported gate kind: {kind!r}")

        diag = np.real(np.diag(rho))
        return _apply_readout_flips(_normalize_probs(diag), self.n, float(self.device.p_ro))

    def probs(
        self,
        spec: AnsatzSpec,
        theta: np.ndarray,
        init_state: np.ndarray,
        *,
        route: bool = True,
    ) -> np.ndarray:
        """Evaluate exact Level-2 per-gate noisy probabilities for spec starting from init_state."""
        if not isinstance(spec, AnsatzSpec):
            raise ContractError(f"Expected AnsatzSpec, got {type(spec)!r}")
        if spec.n_qubits != self.n:
            raise ContractError(f"spec.n_qubits={spec.n_qubits} != DensityMatrixReference.n={self.n}")
        theta_f = _validate_theta(spec, theta)
        for op in spec.ops:
            if op.kind == "CRY":
                raise ContractError("CRY gate execution is forbidden before Phase 11 Extension E1 (D4)")

        if route:
            routed = route_sequence(self.n, spec.ops, self.device, theta=theta_f)
            probs_phys = self.probs_from_ops(routed.routed_ops, init_state)
            return _normalize_probs(
                np.transpose(probs_phys.reshape((2,) * self.n), axes=list(routed.pi)).reshape(-1)
            )
        concrete: list[ConcreteOp] = [
            (op.kind, op.wires, None if op.param_idx is None else float(theta_f[op.param_idx])) for op in spec.ops
        ]
        return self.probs_from_ops(concrete, init_state)
