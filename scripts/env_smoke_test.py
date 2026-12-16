"""Phase 0 environment verification and lock-file generator (§12.4, Gate 0)."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_IMPORTS: list[tuple[str, str]] = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("pyyaml", "yaml"),
    ("pydantic", "pydantic"),
    ("tqdm", "tqdm"),
    ("pennylane", "pennylane"),
    ("pennylane-lightning", "pennylane_lightning"),
    ("torch", "torch"),
    ("gymnasium", "gymnasium"),
    ("stable-baselines3", "stable_baselines3"),
    ("ortools", "ortools"),
    ("protobuf", "google.protobuf"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("sqlalchemy", "sqlalchemy"),
    ("streamlit", "streamlit"),
    ("mlflow", "mlflow"),
    ("httpx", "httpx"),
    ("pytest", "pytest"),
]


def _check_arm64_binary(pkg_name: str) -> str:
    try:
        mod = importlib.import_module(pkg_name)
        if getattr(mod, "__file__", None):
            pkg_dir = Path(mod.__file__).resolve().parent
        elif getattr(mod, "__path__", None):
            pkg_dir = Path(list(mod.__path__)[0]).resolve()
        else:
            return "no-package-path"
        so_files = list(pkg_dir.rglob("*.so")) + list(pkg_dir.rglob("*.dylib"))
        if not so_files:
            return "pure-python/no-so-found"
        res = subprocess.run(
            ["file", str(so_files[0])],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip()
    except Exception as exc:
        return f"check-error: {exc}"


def _probe_pennylane() -> dict[str, Any]:
    import numpy as np
    import pennylane as qml

    results: dict[str, Any] = {}
    for dev_name in ("default.qubit", "lightning.qubit"):
        try:
            dev = qml.device(dev_name, wires=4)

            @qml.qnode(dev)
            def circuit(x: float):
                for w in range(4):
                    qml.RY(x + 0.1 * w, wires=w)
                for w in range(3):
                    qml.CNOT(wires=[w, w + 1])
                return qml.probs(wires=range(4))

            probs = np.asarray(circuit(0.5), dtype=np.float64)
            prob_sum = float(probs.sum())
            ok = probs.shape == (16,) and abs(prob_sum - 1.0) < 1e-12
            results[dev_name] = {
                "ok": ok,
                "prob_sum": prob_sum,
                "err": abs(prob_sum - 1.0),
            }
        except Exception as exc:
            results[dev_name] = {"ok": False, "error": repr(exc)}

    results["lightning_binary_info"] = _check_arm64_binary("pennylane_lightning")
    return results


def _probe_torch() -> dict[str, Any]:
    import torch

    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    x = torch.randn(16, 8, requires_grad=True)
    w = torch.randn(8, 4, requires_grad=True)
    y = (x @ w).pow(2).sum()
    y.backward()
    mps_avail = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    return {
        "ok": x.grad is not None and w.grad is not None and x.device.type == "cpu",
        "device_used": "cpu",
        "mps_available_logged_only": mps_avail,
        "loss": float(y.item()),
    }


def _probe_sb3_ppo() -> dict[str, Any]:
    import gymnasium as gym
    import numpy as np
    from gymnasium import spaces
    from stable_baselines3 import PPO

    class TinyEnv(gym.Env):
        def __init__(self) -> None:
            super().__init__()
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
            self.action_space = spaces.MultiDiscrete([3, 2])
            self._step_count = 0
            self._rng = np.random.default_rng(0)

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            super().reset(seed=seed)
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            self._step_count = 0
            return self._rng.uniform(-0.5, 0.5, size=(4,)).astype(np.float32), {}

        def step(self, action):
            self._step_count += 1
            reward = float(1.0 - 0.1 * int(action[0]))
            obs = self._rng.uniform(-0.5, 0.5, size=(4,)).astype(np.float32)
            terminated = self._step_count >= 20
            return obs, reward, terminated, False, {}

    env = TinyEnv()
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=2, seed=0, device="cpu", verbose=0)
    model.learn(total_timesteps=200)
    obs, _ = env.reset(seed=0)
    act, _ = model.predict(obs, deterministic=True)
    return {"ok": len(act) == 2, "timesteps": 200}


def _probe_cpsat() -> dict[str, Any]:
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    x = model.new_bool_var("x")
    y = model.new_bool_var("y")
    model.add(x + y == 1)
    model.maximize(3 * x + 2 * y)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    status_name = solver.status_name(status)
    return {
        "ok": status == cp_model.OPTIMAL and solver.value(x) == 1 and solver.value(y) == 0,
        "status": status_name,
        "obj": float(solver.objective_value),
    }


def _probe_scipy() -> dict[str, Any]:
    import numpy as np
    from scipy.optimize import linprog, minimize

    res_cobyla = minimize(lambda v: (v[0] - 1.5) ** 2 + (v[1] + 0.5) ** 2, np.array([0.0, 0.0]), method="COBYLA")
    res_lp = linprog(c=[1.0, 2.0], A_ub=[[-1.0, -1.0]], b_ub=[-1.0], bounds=[(0, 1), (0, 1)], method="highs")
    return {
        "ok": bool(res_cobyla.success and res_lp.success),
        "cobyla_fun": float(res_cobyla.fun),
        "linprog_fun": float(res_lp.fun),
    }


def _probe_fastapi() -> dict[str, Any]:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    client = TestClient(app)
    resp = client.get("/health")
    return {"ok": resp.status_code == 200 and resp.json() == {"status": "ok"}, "status_code": resp.status_code}


def _probe_streamlit() -> dict[str, Any]:
    import streamlit as st

    return {"ok": hasattr(st, "__version__"), "version": st.__version__}


def _probe_mlflow() -> dict[str, Any]:
    import mlflow

    db_path = REPO_ROOT / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("qrapid_phase0_smoke")
    with tempfile.TemporaryDirectory() as tmpdir:
        art_file = Path(tmpdir) / "smoke.txt"
        art_file.write_text("phase0_ok\n", encoding="utf-8")
        with mlflow.start_run(run_name="env_smoke_probe") as run:
            mlflow.log_param("probe", "phase0")
            mlflow.log_metric("ok", 1.0)
            mlflow.log_artifact(str(art_file))
            run_id = run.info.run_id
    return {"ok": bool(run_id), "tracking_uri": tracking_uri, "run_id": run_id}


def run_smoke_test(write_lock: bool = True) -> dict[str, Any]:
    """Run all Phase 0 checks, write docs/ENV_REPORT.md, and lock requirements."""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

    py_ver = sys.version_info
    arch = platform.machine()
    mac_ver = platform.mac_ver()[0]
    plat_str = platform.platform()

    print(f"Python: {sys.version}")
    print(f"Platform: {plat_str} | macOS: {mac_ver} | Arch: {arch}")

    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        check=False,
    )
    pip_check_ok = pip_check.returncode == 0
    print(f"pip check ({pip_check.returncode}): {pip_check.stdout.strip() or pip_check.stderr.strip()}")

    versions: dict[str, str] = {}
    import_errors: dict[str, str] = {}
    for dist_name, mod_name in CANDIDATE_IMPORTS:
        try:
            importlib.import_module(mod_name)
            versions[dist_name] = importlib.metadata.version(dist_name)
            print(f"  [OK] {dist_name} == {versions[dist_name]}")
        except Exception as exc:
            import_errors[dist_name] = repr(exc)
            print(f"  [FAIL] {dist_name}: {exc}")

    probes = {
        "pennylane": _probe_pennylane(),
        "torch": _probe_torch(),
        "sb3_ppo": _probe_sb3_ppo(),
        "cpsat": _probe_cpsat(),
        "scipy": _probe_scipy(),
        "fastapi": _probe_fastapi(),
        "streamlit": _probe_streamlit(),
        "mlflow": _probe_mlflow(),
    }

    pl_ok = bool(probes["pennylane"]["default.qubit"].get("ok")) and bool(
        probes["pennylane"]["lightning.qubit"].get("ok")
    )
    all_ok = (
        py_ver[:2] == (3, 12)
        and arch == "arm64"
        and pip_check_ok
        and not import_errors
        and pl_ok
        and all(bool(probes[k].get("ok")) for k in ("torch", "sb3_ppo", "cpsat", "scipy", "fastapi", "streamlit", "mlflow"))
    )

    report_lines = [
        "# Environment Verification Report (Phase 0)",
        "",
        f"- **Timestamp (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Python:** `{platform.python_version()}` (`{sys.executable}`)",
        f"- **Platform:** `{plat_str}`",
        f"- **macOS Version:** `{mac_ver}`",
        f"- **Architecture:** `{arch}`",
        f"- **`pip check`:** `{'PASS' if pip_check_ok else 'FAIL'}` — `{pip_check.stdout.strip()}`",
        f"- **Overall Status:** `{'PASS' if all_ok else 'FAIL'}`",
        "",
        "## Verified Package Versions",
        "",
        "| Package | Version |",
        "|---|---|",
    ]
    for dist_name, _ in CANDIDATE_IMPORTS:
        report_lines.append(f"| `{dist_name}` | `{versions.get(dist_name, 'MISSING')}` |")

    report_lines.extend(
        [
            "",
            "## Functional Probes",
            "",
            f"- **PennyLane `default.qubit`:** `{probes['pennylane']['default.qubit']}`",
            f"- **PennyLane `lightning.qubit`:** `{probes['pennylane']['lightning.qubit']}`",
            f"- **PennyLane Lightning Binary:** `{probes['pennylane']['lightning_binary_info']}`",
            f"- **PyTorch CPU Matmul/Backprop:** `{probes['torch']}`",
            f"- **SB3 PPO 200-step Smoke:** `{probes['sb3_ppo']}`",
            f"- **OR-Tools CP-SAT Toy Model:** `{probes['cpsat']}`",
            f"- **SciPy COBYLA + HiGHS Linprog:** `{probes['scipy']}`",
            f"- **FastAPI TestClient:** `{probes['fastapi']}`",
            f"- **Streamlit Import:** `{probes['streamlit']}`",
            f"- **MLflow SQLite Run:** `{probes['mlflow']}`",
            "",
        ]
    )
    if import_errors:
        report_lines.extend(["## Import Errors", "", f"```json\n{import_errors}\n```", ""])

    report_path = REPO_ROOT / "docs" / "ENV_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {report_path}")

    if all_ok and write_lock:
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=True,
        )
        lock_lines = [
            line
            for line in freeze.stdout.splitlines()
            if not line.startswith("-e ") and not line.startswith("qrapid @")
        ]
        (REPO_ROOT / "requirements.lock").write_text("\n".join(lock_lines) + "\n", encoding="utf-8")
        shutil.copyfile(REPO_ROOT / "requirements.candidate.txt", REPO_ROOT / "requirements.txt")
        print("Wrote requirements.lock and requirements.txt")

    if not all_ok:
        raise SystemExit(1)

    return {"all_ok": all_ok, "versions": versions, "probes": probes}


if __name__ == "__main__":
    run_smoke_test()
