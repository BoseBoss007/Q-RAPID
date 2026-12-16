"""QUBO builder, exact capacity encodings, offline penalty tuner, and brute-force oracle (§5.6, §9.1, §14.6)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from qrapid.allocation.feasibility import (
    _resolve_local_index_map,
    check_allocation,
    feasible_mask_bits,
    plan_capacity_encoding,
    slack_bit_count,
    validate_global_budget,
    validate_int_array,
)
from qrapid.core.config import PenaltyConfig
from qrapid.core.constants import QUBIT_CAP_HARD
from qrapid.core.errors import ContractError, InfeasibleInstance, QubitBudgetExceeded
from qrapid.core.types import DEFER, Allocation, AllocationInstance

_MAX_ENUM_QUBITS = 20


@dataclass(frozen=True)
class VarRef:
    """Reference identifying one QUBO binary variable (§9.1)."""

    kind: Literal["x", "slack"]
    job: int | None
    opt: int | None
    backend: int | None
    bit: int | None


def bits_matrix(n: int) -> np.ndarray:
    """Return (2**n, n) uint8 matrix of basis bitstrings in MSB-first order (§4.1, §9.1)."""
    if n < 0:
        raise ContractError(f"n must be non-negative, got {n}")
    if n > _MAX_ENUM_QUBITS:
        raise QubitBudgetExceeded(n, _MAX_ENUM_QUBITS, f"Cannot enumerate 2^{n} states (limit {_MAX_ENUM_QUBITS})")
    if n == 0:
        return np.zeros((1, 0), dtype=np.uint8)
    states = np.arange(1 << n, dtype=np.uint32)[:, None]
    shifts = np.arange(n - 1, -1, -1, dtype=np.uint32)[None, :]
    return ((states >> shifts) & 1).astype(np.uint8)


def add_squared_linear(
    Q: np.ndarray,
    offset: float,
    idx: list[int],
    w: list[float],
    target: float,
    coeff: float,
) -> float:
    """Add coeff * (sum_k w_k x_k - target)^2 into upper-triangular Q and return new offset (§9.1)."""
    if len(idx) != len(w):
        raise ContractError(f"idx length {len(idx)} != w length {len(w)}")
    t = float(target)
    c = float(coeff)
    new_offset = float(offset) + c * (t ** 2)
    for a, wa_raw in zip(idx, w):
        wa = float(wa_raw)
        Q[a, a] += c * (wa ** 2 - 2.0 * t * wa)
    m = len(idx)
    for p in range(m):
        ip = int(idx[p])
        wp = float(w[p])
        for q in range(p + 1, m):
            iq = int(idx[q])
            wq = float(w[q])
            u, v = (ip, iq) if ip <= iq else (iq, ip)
            Q[u, v] += 2.0 * c * wp * wq
    return float(new_offset)


@dataclass
class QuboProblem:
    """Compiled QUBO problem in upper-triangular float64 representation (§9.1)."""

    n: int
    Q: np.ndarray
    offset: float
    var_index: list[VarRef]
    job_groups: list[list[int]]
    cost_vec: np.ndarray
    cost_offset: float
    c_max: float
    penalties: dict[str, Any]
    e_lb: float
    e_ub: float
    instance: AllocationInstance
    _energies_cache: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _feasible_cache: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _consistent_cache: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def energies(self) -> np.ndarray:
        """Return (2**n,) float64 QUBO energies E(x) = x^T Q x + offset for all basis states."""
        if self._energies_cache is None:
            if self.n == 0:
                self._energies_cache = np.array([float(self.offset)], dtype=np.float64)
            else:
                b_f = bits_matrix(self.n).astype(np.float64)
                e = float(self.offset) + np.sum((b_f @ self.Q) * b_f, axis=1)
                self._energies_cache = np.asarray(e, dtype=np.float64)
        return self._energies_cache

    def feasible_mask(self) -> np.ndarray:
        """Return (2**n,) bool mask of allocation feasibility, ignoring slack bits."""
        if self._feasible_cache is None:
            self._feasible_cache = feasible_mask_bits(self.instance, self.var_index, self.n)
        return self._feasible_cache

    def consistent_mask(self) -> np.ndarray:
        """Return (2**n,) bool mask: allocation feasible AND slack bits exactly match unused capacity."""
        if self._consistent_cache is None:
            mask = self.feasible_mask().copy()
            cap_modes: dict[int, str] = self.penalties.get("capacity_mode_by_backend", {})
            slack_backends = [j for j, mode in cap_modes.items() if mode == "slack"]
            if slack_backends:
                bits = bits_matrix(self.n)
                n_states = bits.shape[0]
                g_to_l = _resolve_local_index_map(len(self.instance.backend_idx), self.instance.backend_idx)
                dem_arr = np.asarray(self.instance.demand, dtype=np.int64)
                cap_arr = np.asarray(self.instance.capacity, dtype=np.int64)

                used = {j: np.zeros(n_states, dtype=np.int64) for j in slack_backends}
                slack_val = {j: np.zeros(n_states, dtype=np.int64) for j in slack_backends}
                for k, ref in enumerate(self.var_index):
                    col = bits[:, k].astype(np.int64)
                    if ref.kind == "x":
                        assert ref.job is not None and ref.opt is not None
                        if ref.opt == DEFER:
                            continue
                        local_j = g_to_l[int(self.instance.options[ref.job][ref.opt].backend_idx)]
                        if local_j in used:
                            used[local_j] += int(dem_arr[ref.job]) * col
                    else:
                        assert ref.backend is not None and ref.bit is not None
                        j = int(ref.backend)
                        if j in slack_val:
                            slack_val[j] += (1 << int(ref.bit)) * col

                for j in slack_backends:
                    mask &= (used[j] + slack_val[j]) == int(cap_arr[j])
            self._consistent_cache = mask
        return self._consistent_cache

    def decode(self, bits: np.ndarray | list[int]) -> Allocation:
        """Decode basis bitstring into Allocation, evaluating feasibility via check_allocation."""
        raw_arr = np.asarray(bits)
        if raw_arr.ndim != 1 or raw_arr.shape != (self.n,):
            raise ContractError(f"Expected 1D bitstring shape ({self.n},), got {raw_arr.shape}")
        if raw_arr.size > 0:
            if raw_arr.dtype == np.bool_:
                raise ContractError("Bitstring must use exact integer/binary 0 or 1, not bool")
            if np.issubdtype(raw_arr.dtype, np.integer):
                if not np.all((raw_arr == 0) | (raw_arr == 1)):
                    raise ContractError("Bitstring integer values must be binary (0 or 1)")
            elif np.issubdtype(raw_arr.dtype, np.floating):
                if not np.all(np.isfinite(raw_arr)) or not np.all((raw_arr == 0.0) | (raw_arr == 1.0)):
                    raise ContractError("Bitstring float values must be exact binary (0.0 or 1.0)")
            else:
                raise ContractError(f"Unsupported bitstring dtype: {raw_arr.dtype!r}")
        arr = raw_arr.astype(np.uint8)

        assign: list[int] = []
        one_hot_ok = True
        for group in self.job_groups:
            sel = [k for k in group if int(arr[k]) == 1]
            if len(sel) == 1:
                opt = self.var_index[sel[0]].opt
                assert opt is not None
                assign.append(int(opt))
            else:
                one_hot_ok = False
                assign.append(DEFER)

        if not one_hot_ok:
            return Allocation(assign=assign, feasible=False, objective=float("inf"))

        ok, _ = check_allocation(self.instance, assign)
        raw_obj = float(self.cost_offset + np.dot(self.cost_vec, arr.astype(np.float64)))
        return Allocation(assign=assign, feasible=bool(ok), objective=raw_obj)

    def objective_vector(self) -> np.ndarray:
        """Return (2**n,) raw objective for feasible states and +inf for infeasible states."""
        feas = self.feasible_mask()
        out = np.full(1 << self.n, np.inf, dtype=np.float64)
        if not feas.any():
            return out
        b_f = bits_matrix(self.n).astype(np.float64)
        raw_vals = float(self.cost_offset) + (b_f @ self.cost_vec)
        out[feas] = raw_vals[feas]
        return out


def _validate_finite_real(value: Any, *, name: str) -> float:
    """Validate value is a non-bool, non-complex finite real number convertible to float."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ContractError(f"{name} must be a real number, got {value!r}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ContractError(f"{name} overflows float64: {value!r}") from exc
    if not math.isfinite(val):
        raise ContractError(f"Non-finite {name}: {value!r}")
    return val


def _validate_instance_for_qubo(inst: AllocationInstance, penalty_cfg: PenaltyConfig) -> list[str]:
    """Validate structural invariants and check whether the 6 conditional slack-theorem assumptions hold."""
    n_jobs = len(inst.jobs)
    if n_jobs < 1:
        raise ContractError("AllocationInstance must contain at least 1 job")
    if (
        len(inst.options) != n_jobs
        or len(inst.raw_cost) != n_jobs
        or len(inst.defer_cost) != n_jobs
        or len(inst.demand) != n_jobs
    ):
        raise ContractError("AllocationInstance per-job sequence lengths do not match len(jobs)")

    cap_arr = validate_int_array(inst.capacity, name="capacity", min_value=0)
    dem_arr = validate_int_array(inst.demand, name="demand", min_value=1)
    if cap_arr.shape[0] != len(inst.backend_idx):
        raise ContractError(f"capacity shape {cap_arr.shape} != ({len(inst.backend_idx)},)")
    g_budget = validate_global_budget(inst.global_budget)

    for i in range(n_jobs):
        if len(inst.raw_cost[i]) != len(inst.options[i]):
            raise ContractError(f"Job {i}: len(raw_cost) != len(options)")
        if not inst.allow_defer and len(inst.options[i]) == 0:
            raise ContractError(f"Job {i} has 0 options with allow_defer=False")
        for c in inst.raw_cost[i]:
            _validate_finite_real(c, name=f"raw_cost[{i}]")
        _validate_finite_real(inst.defer_cost[i], name=f"defer_cost[{i}]")

    for name, kval in (("kappa_A", penalty_cfg.kappa_A), ("kappa_B", penalty_cfg.kappa_B)):
        val_k = _validate_finite_real(kval, name=name)
        if val_k < 0.0:
            raise ContractError(f"{name} must be finite and >= 0, got {kval!r}")

    violations: list[str] = []
    if not inst.allow_defer:
        violations.append("allow_defer=False")
    if float(penalty_cfg.kappa_A) <= 1.0:
        violations.append(f"kappa_A={penalty_cfg.kappa_A} <= 1")
    if float(penalty_cfg.kappa_B) <= 1.0:
        violations.append(f"kappa_B={penalty_cfg.kappa_B} <= 1")
    if g_budget is not None:
        violations.append("global_budget_active(decoder_only)")
    return violations


class QuboBuilder:
    """Compile an AllocationInstance into an exact upper-triangular QuboProblem (§9.1)."""

    def __init__(self, penalty_cfg: PenaltyConfig, qubit_cap: int = QUBIT_CAP_HARD) -> None:
        if qubit_cap < 0:
            raise ContractError(f"qubit_cap must be non-negative, got {qubit_cap}")
        self.penalty_cfg = penalty_cfg
        self.qubit_cap = int(qubit_cap)

    def build(self, inst: AllocationInstance) -> QuboProblem:
        """Build QuboProblem, enforcing Safeguards 1 & 2 and QubitBudgetExceeded."""
        theorem_violations = _validate_instance_for_qubo(inst, self.penalty_cfg)
        enc_map = plan_capacity_encoding(
            inst.options,
            inst.capacity,
            inst.demand,
            backend_idx=inst.backend_idx,
            capacity_mode=self.penalty_cfg.capacity_mode,
        )

        n_jobs = len(inst.jobs)
        g_to_l = _resolve_local_index_map(len(inst.backend_idx), inst.backend_idx)
        cap_arr = np.asarray(inst.capacity, dtype=np.int64)
        dem_arr = np.asarray(inst.demand, dtype=np.int64)

        var_index: list[VarRef] = []
        job_groups: list[list[int]] = []
        shifted_costs: list[float] = []
        cost_offset = 0.0
        backend_job_vars: dict[int, list[tuple[int, int]]] = {j: [] for j in range(len(inst.backend_idx))}

        for i in range(n_jobs):
            group: list[int] = []
            group_raw: list[float] = [float(c) for c in inst.raw_cost[i]]
            for o_idx, opt in enumerate(inst.options[i]):
                k = len(var_index)
                var_index.append(VarRef(kind="x", job=i, opt=o_idx, backend=None, bit=None))
                group.append(k)
                local_j = g_to_l[int(opt.backend_idx)]
                backend_job_vars[local_j].append((i, k))
            if inst.allow_defer:
                k_def = len(var_index)
                var_index.append(VarRef(kind="x", job=i, opt=DEFER, backend=None, bit=None))
                group.append(k_def)
                group_raw.append(float(inst.defer_cost[i]))

            s_i = min(group_raw)
            cost_offset += s_i
            shifted_costs.extend(c - s_i for c in group_raw)
            job_groups.append(group)

        slack_vars_by_backend: dict[int, list[tuple[int, int]]] = {}
        for j in sorted(enc_map.keys()):
            if enc_map[j] != "slack":
                continue
            l_j = slack_bit_count(int(cap_arr[j]))
            s_list: list[tuple[int, int]] = []
            for bit_pos in range(l_j):
                k_s = len(var_index)
                var_index.append(VarRef(kind="slack", job=None, opt=None, backend=j, bit=bit_pos))
                shifted_costs.append(0.0)
                s_list.append((k_s, 1 << bit_pos))
            slack_vars_by_backend[j] = s_list

        n = len(var_index)
        if n > self.qubit_cap:
            raise QubitBudgetExceeded(n, self.qubit_cap)

        cost_vec = np.asarray(shifted_costs, dtype=np.float64)
        raw_max = float(np.max(cost_vec)) if n > 0 else 0.0
        c_max = 1.0 if raw_max < 1e-6 else raw_max
        pen_a = float(self.penalty_cfg.kappa_A) * c_max
        pen_b = float(self.penalty_cfg.kappa_B) * c_max

        Q = np.zeros((n, n), dtype=np.float64)
        offset = 0.0

        # 1. Economic linear terms
        for k in range(n):
            Q[k, k] += float(cost_vec[k])

        # 2. One-hot assignment penalty per job group: A * (1 - sum x_k)^2
        for group in job_groups:
            offset += pen_a
            for k in group:
                Q[k, k] -= pen_a
            for p in range(len(group)):
                kp = group[p]
                for q in range(p + 1, len(group)):
                    kq = group[q]
                    u, v = (kp, kq) if kp <= kq else (kq, kp)
                    Q[u, v] += 2.0 * pen_a

        # 3. Capacity terms per local backend
        for j in sorted(enc_map.keys()):
            mode = enc_map[j]
            if mode == "none":
                continue
            entries = backend_job_vars[j]
            cap_j = int(cap_arr[j])
            if mode == "pairwise":
                for p in range(len(entries)):
                    i1, k1 = entries[p]
                    q1 = int(dem_arr[i1])
                    for q_pos in range(p + 1, len(entries)):
                        i2, k2 = entries[q_pos]
                        q2 = int(dem_arr[i2])
                        if q1 + q2 > cap_j:
                            u, v = (k1, k2) if k1 <= k2 else (k2, k1)
                            Q[u, v] += pen_b
            else:
                idxs = [k for _, k in entries] + [k_s for k_s, _ in slack_vars_by_backend[j]]
                ws = [float(dem_arr[i]) for i, _ in entries] + [float(w_s) for _, w_s in slack_vars_by_backend[j]]
                offset = add_squared_linear(Q, offset, idxs, ws, float(cap_j), pen_b)

        diag = np.diag(Q)
        upper = np.triu(Q, k=1)
        e_lb = float(offset + np.sum(np.minimum(0.0, diag)) + np.sum(np.minimum(0.0, upper)))
        e_ub = float(offset + np.sum(np.maximum(0.0, diag)) + np.sum(np.maximum(0.0, upper)))

        penalties_info: dict[str, Any] = {
            "A": float(pen_a),
            "B": float(pen_b),
            "kappa_A": float(self.penalty_cfg.kappa_A),
            "kappa_B": float(self.penalty_cfg.kappa_B),
            "capacity_mode_requested": self.penalty_cfg.capacity_mode,
            "capacity_mode_by_backend": dict(enc_map),
            "slack_theorem_conditions_met": len(theorem_violations) == 0,
            "theorem_violations": list(theorem_violations),
        }

        return QuboProblem(
            n=n,
            Q=Q,
            offset=float(offset),
            var_index=var_index,
            job_groups=job_groups,
            cost_vec=cost_vec,
            cost_offset=float(cost_offset),
            c_max=float(c_max),
            penalties=penalties_info,
            e_lb=e_lb,
            e_ub=e_ub,
            instance=inst,
        )


def brute_force_oracle(qp: QuboProblem) -> tuple[np.ndarray, float, float]:
    """Exhaustively evaluate qp and return (best_feasible_bits, best_raw_objective, e_min_all) (§9.1)."""
    feas = qp.feasible_mask()
    energies = qp.energies()
    e_min_all = float(np.min(energies))
    if not feas.any():
        raise InfeasibleInstance("QuboProblem has no feasible basis states")
    obj = qp.objective_vector()
    best_idx = int(np.argmin(obj))
    best_bits = bits_matrix(qp.n)[best_idx].copy()
    return best_bits, float(obj[best_idx]), e_min_all


def tune_penalties(
    inst: AllocationInstance,
    builder_cfg: PenaltyConfig,
    kappa0: float = 2.0,
    growth: float = 1.5,
    kappa_max: float = 16.0,
    *,
    qubit_cap: int = QUBIT_CAP_HARD,
) -> tuple[QuboProblem, dict[str, Any]]:
    """Offline-only penalty scaling until all QUBO global minimisers match oracle feasibility/objective (§9.1)."""
    if kappa0 <= 0.0 or growth <= 1.0 or kappa_max < kappa0:
        raise ContractError(
            f"Invalid tuning parameters: kappa0={kappa0}, growth={growth}, kappa_max={kappa_max}"
        )

    kappa = float(kappa0)
    iterations = 0
    last_qp: QuboProblem | None = None
    last_kappa = kappa

    while kappa <= float(kappa_max) + 1e-12:
        iterations += 1
        cfg_iter = builder_cfg.model_copy(update={"kappa_A": kappa, "kappa_B": kappa})
        qp = QuboBuilder(cfg_iter, qubit_cap=qubit_cap).build(inst)
        last_qp = qp
        last_kappa = kappa

        feas = qp.feasible_mask()
        if not feas.any():
            return qp, {
                "kappa": float(kappa),
                "tuned": False,
                "iterations": iterations,
                "ratio_to_cmax": float(kappa),
                "reason": "infeasible_instance",
            }

        _, oracle_obj, e_min = brute_force_oracle(qp)
        energies = qp.energies()
        obj = qp.objective_vector()
        min_mask = energies <= (e_min + 1e-12)
        if bool(np.all(feas[min_mask]) and np.all(np.abs(obj[min_mask] - oracle_obj) <= 1e-9)):
            return qp, {
                "kappa": float(kappa),
                "tuned": True,
                "iterations": iterations,
                "ratio_to_cmax": float(kappa),
            }

        kappa *= float(growth)

    assert last_qp is not None
    return last_qp, {
        "kappa": float(last_kappa),
        "tuned": False,
        "iterations": iterations,
        "ratio_to_cmax": float(last_kappa),
    }
