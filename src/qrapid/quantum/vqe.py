"""Variational Quantum Eigensolver (VQE) loop and optimization drivers (§5.8, §6.4, §14.8, ADR-0004)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy.optimize import minimize

from qrapid.core.constants import QUBIT_CAP_HARD
from qrapid.core.errors import ContractError, QubitBudgetExceeded
from qrapid.quantum.ansatz import AnsatzSpec, OptimizerDeviceSpec, initial_state
from qrapid.quantum.engines import Engine, FastSimEngine, PennyLaneEngine, _normalize_probs
from qrapid.quantum.qubo import QuboProblem
from qrapid.quantum.resources import circuit_counts
from qrapid.quantum.sampling import sample_bitstrings

OptimizerKind = Literal["cobyla", "adam", "spsa"]
ObjectiveMode = Literal["ideal", "shot"]


@dataclass
class VQEConfig:
    """Configuration for VQE and QAOA optimization (§14.8)."""

    optimizer: OptimizerKind = "cobyla"
    mode: ObjectiveMode = "ideal"
    max_evals: int = 150
    shots_final: int = 1024
    shots_in_loop: int = 256
    time_limit_s: float = 5.0
    patience: int = 20
    tol: float = 1e-4
    theta_init: Literal["zeros", "small_normal", "uniform"] = "small_normal"
    init_scale: float = 0.1
    adam_lr: float = 0.05
    seed: int = 0


@dataclass
class VQEResult:
    """VQE optimization result matching all 14 V2 §14.8 fields."""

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
    spec: AnsatzSpec
    counts: dict[str, Any]


class _StopOpt(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def normalize_energy(energy: float, e_lb: float, e_ub: float) -> float:
    """Normalized energy in ~[0, 1] with +1e-12 degeneracy safeguard (D4)."""
    denom = max(0.0, float(e_ub) - float(e_lb)) + 1e-12
    return float((float(energy) - float(e_lb)) / denom)


def _validate_vqe_cfg(cfg: VQEConfig) -> None:
    if not isinstance(cfg, VQEConfig):
        raise ContractError(f"Expected VQEConfig, got {type(cfg)!r}")
    if cfg.optimizer not in ("cobyla", "adam", "spsa"):
        raise ContractError(f"Unknown VQE optimizer: {cfg.optimizer!r}")
    if cfg.mode not in ("ideal", "shot"):
        raise ContractError(f"Unknown VQE mode: {cfg.mode!r}")
    if isinstance(cfg.max_evals, bool) or cfg.max_evals < 1:
        raise ContractError(f"max_evals must be integer >= 1, got {cfg.max_evals!r}")
    if isinstance(cfg.shots_final, bool) or cfg.shots_final < 0:
        raise ContractError(f"shots_final must be integer >= 0, got {cfg.shots_final!r}")
    if isinstance(cfg.shots_in_loop, bool) or cfg.shots_in_loop < 1:
        raise ContractError(f"shots_in_loop must be integer >= 1, got {cfg.shots_in_loop!r}")
    if not math.isfinite(float(cfg.time_limit_s)) or float(cfg.time_limit_s) < 0.0:
        raise ContractError(f"time_limit_s must be finite >= 0, got {cfg.time_limit_s!r}")
    if isinstance(cfg.patience, bool) or cfg.patience < 1:
        raise ContractError(f"patience must be integer >= 1, got {cfg.patience!r}")
    if not math.isfinite(float(cfg.tol)) or float(cfg.tol) < 0.0:
        raise ContractError(f"tol must be finite >= 0, got {cfg.tol!r}")
    if cfg.theta_init not in ("zeros", "small_normal", "uniform"):
        raise ContractError(f"Unknown theta_init: {cfg.theta_init!r}")
    if isinstance(cfg.init_scale, bool) or not math.isfinite(float(cfg.init_scale)) or float(cfg.init_scale) < 0.0:
        raise ContractError(f"init_scale must be finite >= 0, got {cfg.init_scale!r}")
    if isinstance(cfg.adam_lr, bool) or not math.isfinite(float(cfg.adam_lr)) or float(cfg.adam_lr) <= 0.0:
        raise ContractError(f"adam_lr must be finite > 0, got {cfg.adam_lr!r}")


def _init_theta(n_params: int, cfg: VQEConfig, rng: np.random.Generator) -> np.ndarray:
    if n_params == 0:
        return np.zeros(0, dtype=np.float64)
    if cfg.theta_init == "zeros":
        return np.zeros(n_params, dtype=np.float64)
    if cfg.theta_init == "small_normal":
        return rng.normal(0.0, float(cfg.init_scale), size=n_params).astype(np.float64)
    return rng.uniform(-math.pi, math.pi, size=n_params).astype(np.float64)


def run_optimization_loop(
    *,
    theta_init: np.ndarray,
    e_diag: np.ndarray,
    e_lb: float,
    e_ub: float,
    cfg: VQEConfig,
    rng: np.random.Generator,
    prob_fn: Callable[[np.ndarray], np.ndarray],
    val_grad_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
) -> tuple[np.ndarray, list[float], np.ndarray, int, float, bool, bool]:
    """Shared classical optimization loop enforcing max_evals, timeout, and rolling patience."""
    t0 = time.perf_counter()
    dim = len(e_diag)
    n_params = len(theta_init)

    n_evals = 0
    best_obs_energy = float("inf")
    best_theta = theta_init.copy()
    best_probs: np.ndarray | None = None
    energy_trace: list[float] = []
    best_norm_trace: list[float] = []
    converged = False
    timed_out = False

    def _record_step(vec: np.ndarray, probs: np.ndarray | None, raw_energy: float) -> float:
        nonlocal n_evals, best_obs_energy, best_theta, best_probs, converged, timed_out
        if cfg.mode == "shot" and probs is not None:
            idx = rng.choice(dim, size=int(cfg.shots_in_loop), replace=True, p=probs)
            obs_e = float(np.mean(e_diag[idx]))
        else:
            obs_e = float(raw_energy)

        n_evals += 1
        if obs_e < best_obs_energy:
            best_obs_energy = obs_e
            best_theta = vec.copy()
            if probs is not None:
                best_probs = probs

        energy_trace.append(best_obs_energy)
        best_norm_trace.append(normalize_energy(best_obs_energy, e_lb, e_ub))

        if n_evals >= int(cfg.max_evals):
            raise _StopOpt("budget")
        if (time.perf_counter() - t0) >= float(cfg.time_limit_s):
            timed_out = True
            raise _StopOpt("timeout")
        if len(best_norm_trace) > int(cfg.patience):
            if (best_norm_trace[-1 - int(cfg.patience)] - best_norm_trace[-1]) < float(cfg.tol):
                converged = True
                raise _StopOpt("converged")
        return obs_e

    def _evaluate(vec_raw: np.ndarray) -> float:
        vec = np.asarray(vec_raw, dtype=np.float64)
        if n_evals >= int(cfg.max_evals):
            raise _StopOpt("budget")
        if n_evals >= 1 and (time.perf_counter() - t0) >= float(cfg.time_limit_s):
            nonlocal timed_out
            timed_out = True
            raise _StopOpt("timeout")
        probs = _normalize_probs(prob_fn(vec))
        e_exact = float(np.dot(probs, e_diag))
        return _record_step(vec, probs, e_exact)

    try:
        if n_params == 0:
            _evaluate(theta_init)
        elif cfg.optimizer == "cobyla":
            # Evaluate initial point cleanly first so best_theta/energy_trace always starts at theta0
            _evaluate(theta_init)
            rem_evals = int(cfg.max_evals) - n_evals
            if rem_evals > 0:
                minimize(
                    _evaluate,
                    theta_init,
                    method="COBYLA",
                    options={"rhobeg": 0.5, "maxiter": max(1, rem_evals + 5), "catol": 1e-8},
                )
        elif cfg.optimizer == "spsa":
            _evaluate(theta_init)
            theta_cur = theta_init.copy()
            a0, c0, big_a = 0.2, 0.1, 10.0
            alpha_spsa, gamma_spsa = 0.602, 0.101
            step = 0
            while n_evals < int(cfg.max_evals):
                ak = a0 / ((step + 1.0 + big_a) ** alpha_spsa)
                ck = c0 / ((step + 1.0) ** gamma_spsa)
                delta = rng.choice([-1.0, 1.0], size=n_params).astype(np.float64)
                y_plus = _evaluate(theta_cur + ck * delta)
                if n_evals >= int(cfg.max_evals):
                    break
                y_minus = _evaluate(theta_cur - ck * delta)
                ghat = ((y_plus - y_minus) / (2.0 * ck)) * delta
                theta_cur = theta_cur - ak * ghat
                step += 1
        elif cfg.optimizer == "adam":
            if val_grad_fn is None:
                raise ContractError("Adam optimizer requires val_grad_fn (PennyLaneEngine default.qubit ideal mode)")
            theta_cur = theta_init.copy()
            m_vec = np.zeros_like(theta_cur)
            v_vec = np.zeros_like(theta_cur)
            b1, b2, eps = 0.9, 0.999, 1e-8
            step = 0
            while n_evals < int(cfg.max_evals):
                if n_evals >= 1 and (time.perf_counter() - t0) >= float(cfg.time_limit_s):
                    timed_out = True
                    raise _StopOpt("timeout")
                e_val, grad = val_grad_fn(theta_cur)
                step += 1
                _record_step(theta_cur, None, e_val)
                m_vec = b1 * m_vec + (1.0 - b1) * grad
                v_vec = b2 * v_vec + (1.0 - b2) * (grad ** 2)
                m_hat = m_vec / (1.0 - (b1 ** step))
                v_hat = v_vec / (1.0 - (b2 ** step))
                theta_cur = theta_cur - float(cfg.adam_lr) * m_hat / (np.sqrt(v_hat) + eps)
        else:
            raise ContractError(f"Unknown optimizer: {cfg.optimizer!r}")
    except _StopOpt:
        pass

    if best_probs is None:
        best_probs = _normalize_probs(prob_fn(best_theta))
    wall_s = float(time.perf_counter() - t0)
    return best_theta, energy_trace, best_probs, n_evals, wall_s, converged, timed_out


def run_vqe(
    qp: QuboProblem,
    spec: AnsatzSpec,
    engine: Engine,
    cfg: VQEConfig,
    rng: np.random.Generator,
    theta0: np.ndarray | None = None,
    *,
    device: OptimizerDeviceSpec | None = None,
) -> VQEResult:
    """Execute VQE loop and final finite-shot sampling for QuboProblem (§6.4, §14.8, ADR-0004)."""
    if not isinstance(qp, QuboProblem):
        raise ContractError(f"Expected QuboProblem, got {type(qp)!r}")
    if not isinstance(spec, AnsatzSpec):
        raise ContractError(f"Expected AnsatzSpec, got {type(spec)!r}")
    if not isinstance(rng, np.random.Generator):
        raise ContractError(f"Expected np.random.Generator, got {type(rng)!r}")
    if device is not None and not isinstance(device, OptimizerDeviceSpec):
        raise ContractError(f"Expected OptimizerDeviceSpec or None, got {type(device)!r}")
    _validate_vqe_cfg(cfg)

    n = int(qp.n)
    if n != spec.n_qubits:
        raise ContractError(f"qp.n={n} != spec.n_qubits={spec.n_qubits}")
    if n < 1:
        raise ContractError(f"VQE requires n >= 1, got {n}")
    if n > QUBIT_CAP_HARD:
        raise QubitBudgetExceeded(n, QUBIT_CAP_HARD)

    if cfg.optimizer == "adam":
        if not isinstance(engine, PennyLaneEngine):
            raise ContractError(
                f"Adam optimizer requires PennyLaneEngine('default.qubit') in ideal mode, got {type(engine)!r}"
            )
        if engine.device != "default.qubit":
            raise ContractError(f"Adam optimizer requires PennyLaneEngine device='default.qubit', got {engine.device!r}")
        if cfg.mode != "ideal":
            raise ContractError(f"Adam optimizer requires mode='ideal', got {cfg.mode!r}")

    req_len = max(spec.n_params(), spec.required_theta_len())
    if theta0 is not None:
        arr0 = np.asarray(theta0)
        if arr0.ndim != 1 or arr0.dtype == np.bool_ or not (
            np.issubdtype(arr0.dtype, np.integer) or np.issubdtype(arr0.dtype, np.floating)
        ):
            raise ContractError(f"theta0 must be a 1D real array, got shape={arr0.shape}, dtype={arr0.dtype!r}")
        theta_init = arr0.astype(np.float64, copy=True)
        if len(theta_init) < req_len or not np.all(np.isfinite(theta_init)):
            raise ContractError(f"Invalid theta0: length {len(theta_init)} < {req_len} or non-finite")
    else:
        theta_init = _init_theta(req_len, cfg, rng)

    init_sv = initial_state(spec, qp)
    e_diag = qp.energies()

    val_grad_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None
    if cfg.optimizer == "adam":
        assert isinstance(engine, PennyLaneEngine)
        val_grad_fn = lambda vec: engine.value_and_grad(spec, vec, e_diag, init_state=init_sv)

    best_theta, energy_trace, best_probs, n_evals, wall_s, converged, timed_out = run_optimization_loop(
        theta_init=theta_init,
        e_diag=e_diag,
        e_lb=float(qp.e_lb),
        e_ub=float(qp.e_ub),
        cfg=cfg,
        rng=rng,
        prob_fn=lambda vec: engine.probs(spec, vec, init_sv),
        val_grad_fn=val_grad_fn,
    )

    best_energy = float(np.dot(best_probs, e_diag))
    best_energy_norm = normalize_energy(best_energy, float(qp.e_lb), float(qp.e_ub))
    feas_mask = qp.feasible_mask()
    cons_mask = qp.consistent_mask()
    p_alloc_feas = float(np.sum(best_probs[feas_mask]))
    p_qubo_consistent = float(np.sum(best_probs[cons_mask]))

    samples = sample_bitstrings(best_probs, n, int(cfg.shots_final), rng)

    dev_spec = getattr(engine, "device", None)
    counts_device = device if device is not None else (dev_spec if isinstance(dev_spec, OptimizerDeviceSpec) else None)
    counts = circuit_counts(spec, qp, device=counts_device)

    return VQEResult(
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
        spec=spec,
        counts=counts,
    )


def build_fast_engine_for_device(n: int, device: OptimizerDeviceSpec | None = None, *, qp: QuboProblem | None = None) -> Engine:
    """Construct FastSimEngine wrapped with OptimizerDeviceSpec metadata for consistent routing/noise (H-1)."""
    from qrapid.quantum.engines import NoisyEngineWrapper

    base = FastSimEngine(n)
    if device is None:
        return base
    return NoisyEngineWrapper(base, device, qp=qp)
