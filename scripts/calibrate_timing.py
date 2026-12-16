"""Phase 0 timing and peak-memory calibration (§5.9, §12.6, §12.8, Gate 0)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from qrapid.core.constants import (
    K_MAX_GATES,
    MEM_CEILING_MB,
    memory_estimate_bytes,
    memory_estimate_mb,
    statevector_bytes,
)
from qrapid.core.runtime import configure_runtime, peak_rss_mb

REPO_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_QUBITS = [6, 9, 12, 14]


def _numpy_eval_benchmark(n: int, n_layers: int = 2, repeats: int = 50) -> dict[str, Any]:
    """Benchmark NumPy tensordot statevector simulation (same mechanics as FastSimEngine)."""
    rng = np.random.default_rng(42)
    theta = rng.uniform(-np.pi, np.pi, size=(n_layers * n,))

    def run_once() -> np.ndarray:
        psi = np.zeros((1 << n,), dtype=np.complex128)
        psi[0] = 1.0
        psi_t = psi.reshape((2,) * n)
        idx = 0
        for _ in range(n_layers):
            for q in range(n):
                ang = float(theta[idx])
                idx += 1
                c, s = math.cos(ang / 2.0), math.sin(ang / 2.0)
                gate = np.array([[c, -s], [s, c]], dtype=np.complex128)
                psi_t = np.tensordot(gate, psi_t, axes=([1], [q]))
                psi_t = np.moveaxis(psi_t, 0, q)
            for q in range(n - 1):
                sl = [slice(None)] * n
                sl[q] = 1
                sl[q + 1] = 1
                psi_t[tuple(sl)] *= -1.0
        probs = np.abs(psi_t.reshape(-1)) ** 2
        return probs

    # Warmup
    _ = run_once()
    t0 = time.perf_counter()
    for _ in range(repeats):
        p = run_once()
    elapsed = time.perf_counter() - t0
    assert abs(float(p.sum()) - 1.0) < 1e-12
    return {
        "mean_eval_ms": (elapsed / repeats) * 1000.0,
        "repeats": repeats,
        "n_gates": n_layers * (n + max(0, n - 1)),
    }


def _pennylane_eval_benchmark(
    n: int,
    device_name: str,
    n_layers: int = 2,
    repeats: int = 10,
    with_backprop: bool = False,
) -> dict[str, Any]:
    import pennylane as qml
    import torch

    dev = qml.device(device_name, wires=n)
    interface = "torch" if with_backprop else "numpy"
    diff_method = "backprop" if with_backprop else None

    @qml.qnode(dev, interface=interface, diff_method=diff_method)
    def circuit(params):
        idx = 0
        for _ in range(n_layers):
            for q in range(n):
                qml.RY(params[idx], wires=q)
                idx += 1
            for q in range(n - 1):
                qml.CZ(wires=[q, q + 1])
        return qml.probs(wires=range(n))

    rng = np.random.default_rng(42)
    raw = rng.uniform(-np.pi, np.pi, size=(n_layers * n,))
    if with_backprop:
        e_diag = torch.linspace(-1.0, 1.0, 1 << n, dtype=torch.float64)
        p_t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        # Warmup
        loss = (circuit(p_t) * e_diag).sum()
        loss.backward()
        t0 = time.perf_counter()
        for _ in range(repeats):
            p_t.grad = None
            loss = (circuit(p_t) * e_diag).sum()
            loss.backward()
        elapsed = time.perf_counter() - t0
    else:
        _ = circuit(raw)
        t0 = time.perf_counter()
        for _ in range(repeats):
            probs = circuit(raw)
        elapsed = time.perf_counter() - t0
        assert abs(float(np.sum(probs)) - 1.0) < 1e-12

    return {
        "mean_eval_ms": (elapsed / repeats) * 1000.0,
        "repeats": repeats,
        "n_gates": n_layers * (n + max(0, n - 1)),
    }


def _measure_rss_subprocess(n: int, mode: str, n_gates: int = K_MAX_GATES) -> dict[str, Any]:
    """Measure process peak RSS in an isolated Python subprocess."""
    code = f"""
import json, math
import numpy as np
from qrapid.core.runtime import configure_runtime, peak_rss_mb
configure_runtime()
base_rss = peak_rss_mb()
n = {n}
n_gates = {n_gates}
mode = {mode!r}
if mode == "numpy":
    psi = np.zeros((1 << n,), dtype=np.complex128)
    psi[0] = 1.0
    psi_t = psi.reshape((2,) * n)
    gate = np.array([[0.8, -0.6], [0.6, 0.8]], dtype=np.complex128)
    for g in range(n_gates):
        q = g % n
        psi_t = np.tensordot(gate, psi_t, axes=([1], [q]))
        psi_t = np.moveaxis(psi_t, 0, q)
    probs = np.abs(psi_t.reshape(-1)) ** 2
    e_diag = np.ones(1 << n, dtype=np.float64)
    _ = float((probs * e_diag).sum())
else:
    import pennylane as qml
    import torch
    dev = qml.device("default.qubit", wires=n)
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(params):
        for g in range(n_gates):
            qml.RY(params[g], wires=g % n)
        return qml.probs(wires=range(n))
    p = torch.zeros(n_gates, dtype=torch.float64, requires_grad=True)
    e_diag = torch.ones(1 << n, dtype=torch.float64)
    loss = (circuit(p) * e_diag).sum()
    loss.backward()
after_rss = peak_rss_mb()
print(json.dumps({{"baseline_rss_mb": base_rss, "peak_rss_mb": after_rss, "delta_rss_mb": max(0.0, after_rss - base_rss)}}))
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout.strip().splitlines()[-1])
    est_bytes = memory_estimate_bytes(n, n_gates, mode)  # type: ignore[arg-type]
    est_mb = memory_estimate_mb(n, n_gates, mode)  # type: ignore[arg-type]
    data["statevector_bytes"] = statevector_bytes(n)
    data["model_estimate_bytes"] = est_bytes
    data["model_estimate_mb"] = est_mb
    data["n_gates"] = n_gates
    data["mode"] = mode
    return data


def run_calibration(out_path: Path = REPO_ROOT / "calibration.json") -> dict[str, Any]:
    configure_runtime()
    timing: dict[str, dict[str, Any]] = {}
    memory_comparison: list[dict[str, Any]] = []

    for n in CALIBRATION_QUBITS:
        repeats_np = 100 if n <= 12 else 30
        repeats_pl = 20 if n <= 12 else 8
        np_res = _numpy_eval_benchmark(n, n_layers=2, repeats=repeats_np)
        pl_def = _pennylane_eval_benchmark(n, "default.qubit", n_layers=2, repeats=repeats_pl, with_backprop=False)
        pl_lgt = _pennylane_eval_benchmark(n, "lightning.qubit", n_layers=2, repeats=repeats_pl, with_backprop=False)
        pl_bp = _pennylane_eval_benchmark(n, "default.qubit", n_layers=2, repeats=repeats_pl, with_backprop=True)
        timing[str(n)] = {
            "numpy_fastsim_style": np_res,
            "pennylane_default": pl_def,
            "pennylane_lightning": pl_lgt,
            "pennylane_backprop": pl_bp,
        }

    for n in CALIBRATION_QUBITS:
        for mode in ("numpy", "pennylane_backprop"):
            entry = _measure_rss_subprocess(n, mode, n_gates=K_MAX_GATES)
            entry["n"] = n
            memory_comparison.append(entry)

    t12_np_s = timing["12"]["numpy_fastsim_style"]["mean_eval_ms"] / 1000.0
    ddqn_est_episode_s = 170.0 * t12_np_s + 0.05  # ~24 steps * (6 + 1) evals + COBYLA/PyTorch overhead
    est_3000_ddqn_min = (3000.0 * ddqn_est_episode_s) / 60.0

    sim_cal: dict[str, Any] = {
        "lambda_base": None,
        "profit_scale_S_P": None,
        "status": "pending_phase_2_simulator",
    }
    try:
        from qrapid.envs.backends import load_catalog
        from qrapid.envs.qaas_sim import calibrate_arrival_rate, calibrate_profit_scale

        cat = load_catalog(REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")
        # Write timing/memory portion first so calibrate_* updates simulator_calibration cleanly
    except Exception:
        cat = None

    result: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "qubit_levels": CALIBRATION_QUBITS,
        "mem_ceiling_mb": MEM_CEILING_MB,
        "current_process_rss_mb": peak_rss_mb(),
        "timing": timing,
        "memory_model_vs_measured": memory_comparison,
        "feasibility_estimates": {
            "ddqn_est_evals_per_episode": 170,
            "ddqn_est_episode_s_at_n12": ddqn_est_episode_s,
            "ddqn_est_3000_episodes_min": est_3000_ddqn_min,
            "note": "Exact Mode-R PPO VQE step latency will be measured in Phase 7 after simulator + VQE integration.",
        },
        "simulator_calibration": sim_cal,
    }

    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if cat is not None:
        lam = calibrate_arrival_rate(cat, target_util=0.7, seed=0, calibration_path=out_path)
        calibrate_profit_scale(cat, arrival_rate=lam, seed=0, calibration_path=out_path)
    print(f"Wrote {out_path}")
    return json.loads(out_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 0 timing and memory calibration.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "calibration.json")
    args = parser.parse_args()
    run_calibration(args.out)
