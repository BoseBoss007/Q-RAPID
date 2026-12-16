"""Phase 0 acceptance gate tests (Gate 0: environment & calibration)."""

from __future__ import annotations

import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "yaml",
    "pydantic",
    "tqdm",
    "pennylane",
    "pennylane_lightning",
    "torch",
    "gymnasium",
    "stable_baselines3",
    "ortools",
    "google.protobuf",
    "fastapi",
    "uvicorn",
    "sqlalchemy",
    "streamlit",
    "mlflow",
    "httpx",
    "pytest",
]


@pytest.mark.gate0
def test_python_and_arch() -> None:
    assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"
    assert platform.machine() == "arm64", f"Expected arm64, got {platform.machine()}"


@pytest.mark.gate0
def test_pip_check_clean() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"pip check failed: {res.stdout}\n{res.stderr}"


@pytest.mark.gate0
def test_all_imports() -> None:
    for mod in EXPECTED_PACKAGES:
        importlib.import_module(mod)


@pytest.mark.gate0
def test_pennylane_probs_sum() -> None:
    import pennylane as qml

    for dev_name in ("default.qubit", "lightning.qubit"):
        dev = qml.device(dev_name, wires=4)

        @qml.qnode(dev)
        def circuit():
            for w in range(4):
                qml.RY(0.3 + 0.1 * w, wires=w)
            qml.CNOT(wires=[0, 1])
            qml.CZ(wires=[2, 3])
            return qml.probs(wires=range(4))

        probs = np.asarray(circuit(), dtype=np.float64)
        assert probs.shape == (16,)
        assert abs(float(probs.sum()) - 1.0) < 1e-12


@pytest.mark.gate0
def test_sb3_ppo_smoke() -> None:
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO

    class _TrivialEnv(gym.Env):
        def __init__(self) -> None:
            super().__init__()
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
            self.action_space = spaces.MultiDiscrete([3, 2])
            self._t = 0
            self._rng = np.random.default_rng(0)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            self._t = 0
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            self._t += 1
            return self._rng.uniform(-0.5, 0.5, size=4).astype(np.float32), 1.0, self._t >= 16, False, {}

    env = _TrivialEnv()
    model = PPO("MlpPolicy", env, n_steps=32, batch_size=16, n_epochs=2, seed=0, device="cpu", verbose=0)
    model.learn(total_timesteps=200)
    obs, _ = env.reset(seed=0)
    act, _ = model.predict(obs, deterministic=True)
    assert act.shape == (2,)


@pytest.mark.gate0
def test_cpsat_toy_optimal() -> None:
    from ortools.sat.python import cp_model

    m = cp_model.CpModel()
    x = m.new_bool_var("x")
    y = m.new_bool_var("y")
    m.add(x + y == 1)
    m.maximize(5 * x + 2 * y)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.solve(m)
    assert status == cp_model.OPTIMAL
    assert solver.value(x) == 1
    assert solver.value(y) == 0


@pytest.mark.gate0
def test_env_artifacts_and_calibration() -> None:
    assert (REPO_ROOT / "requirements.lock").exists()
    assert (REPO_ROOT / "requirements.txt").exists()
    assert (REPO_ROOT / "docs" / "ENV_REPORT.md").exists()

    cal_path = REPO_ROOT / "calibration.json"
    assert cal_path.exists(), "calibration.json missing; run scripts/calibrate_timing.py"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    for n in (6, 9, 12, 14):
        key = str(n)
        assert key in cal["timing"]
        assert "numpy_fastsim_style" in cal["timing"][key]
        assert "pennylane_default" in cal["timing"][key]
        assert cal["timing"][key]["numpy_fastsim_style"]["mean_eval_ms"] > 0
        assert cal["timing"][key]["pennylane_default"]["mean_eval_ms"] > 0

    mem_rows = cal["memory_model_vs_measured"]
    assert len(mem_rows) >= 8
    measured_pairs = {(row["n"], row["mode"]) for row in mem_rows}
    for n in (6, 9, 12, 14):
        assert (n, "numpy") in measured_pairs
        assert (n, "pennylane_backprop") in measured_pairs
