# Environment Verification Report (Phase 0)

- **Timestamp (UTC):** 2026-12-16T02:48:24.372936+00:00
- **Python:** `3.12.14` (`/Users/ramit071/Documents/Q-RAPID/.venv/bin/python`)
- **Platform:** `macOS-27.3-arm64-arm-64bit`
- **macOS Version:** `27.3`
- **Architecture:** `arm64`
- **`pip check`:** `PASS` — `No broken requirements found.`
- **Overall Status:** `PASS`

## Verified Package Versions

| Package | Version |
|---|---|
| `numpy` | `2.5.5` |
| `scipy` | `1.18.1` |
| `pandas` | `3.1.2` |
| `matplotlib` | `3.11.2` |
| `pyyaml` | `6.0.4` |
| `pydantic` | `2.14.4` |
| `tqdm` | `4.70.1` |
| `pennylane` | `0.45.1` |
| `pennylane-lightning` | `0.45.0` |
| `torch` | `2.15.0` |
| `gymnasium` | `1.4.0` |
| `stable-baselines3` | `2.9.2` |
| `ortools` | `9.15.6755` |
| `protobuf` | `6.33.3` |
| `fastapi` | `0.168.0` |
| `uvicorn` | `0.56.0` |
| `sqlalchemy` | `2.1.10` |
| `streamlit` | `1.68.0` |
| `mlflow` | `3.18.1` |
| `httpx` | `0.29.0` |
| `pytest` | `9.2.0` |

## Functional Probes

- **PennyLane `default.qubit`:** `{'ok': True, 'prob_sum': 0.9999999999999998, 'err': 2.220446049250313e-16}`
- **PennyLane `lightning.qubit`:** `{'ok': True, 'prob_sum': 0.9999999999999998, 'err': 2.220446049250313e-16}`
- **PennyLane Lightning Binary:** `/Users/ramit071/Documents/Q-RAPID/.venv/lib/python3.12/site-packages/pennylane_lightning/lightning_qubit_ops.cpython-312-darwin.so: Mach-O 64-bit bundle arm64`
- **PyTorch CPU Matmul/Backprop:** `{'ok': True, 'device_used': 'cpu', 'mps_available_logged_only': False, 'loss': 405.9464416503906}`
- **SB3 PPO 200-step Smoke:** `{'ok': True, 'timesteps': 200}`
- **OR-Tools CP-SAT Toy Model:** `{'ok': True, 'status': 'OPTIMAL', 'obj': 3.0}`
- **SciPy COBYLA + HiGHS Linprog:** `{'ok': True, 'cobyla_fun': 2.4569402933316455e-09, 'linprog_fun': 1.0}`
- **FastAPI TestClient:** `{'ok': True, 'status_code': 200}`
- **Streamlit Import:** `{'ok': True, 'version': '1.68.0'}`
- **MLflow SQLite Run:** `{'ok': True, 'tracking_uri': 'sqlite:////Users/ramit071/Documents/Q-RAPID/mlflow.db', 'run_id': '6206fb1f04c64a4198d88d1c5a3dc686'}`
