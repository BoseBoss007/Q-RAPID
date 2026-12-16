# Findings Log

Unexpected measurements, calibration results, soft-test records, and empirical observations are logged here without cherry-picking.

## Phase 0: Environment Verification & Calibration (2026-12-16)

- **Environment:** Python `3.12.14` (`arm64`, macOS `27.3`), installed via Homebrew (`python@3.12`). All 21 candidate dependency pins in `requirements.candidate.txt` plus `pytest==9.2.0` installed cleanly with `pip check` reporting zero broken requirements and zero pin relaxations.
- **Native arm64 binary:** `pennylane_lightning/lightning_qubit_ops.cpython-312-darwin.so` verified as `Mach-O 64-bit bundle arm64`.
- **Timing calibration (`calibration.json`):**
  - `n=6` (22 gates): NumPy tensordot `0.094 ms`, PennyLane `default.qubit` `0.984 ms`, `lightning.qubit` `0.464 ms`, `backprop` `2.520 ms`.
  - `n=9` (34 gates): NumPy tensordot `0.180 ms`, PennyLane `default.qubit` `1.601 ms`, `lightning.qubit` `0.649 ms`, `backprop` `4.056 ms`.
  - `n=12` (46 gates): NumPy tensordot `0.587 ms`, PennyLane `default.qubit` `3.417 ms`, `lightning.qubit` `0.889 ms`, `backprop` `7.287 ms`.
  - `n=14` (54 gates): NumPy tensordot `1.504 ms`, PennyLane `default.qubit` `5.217 ms`, `lightning.qubit` `1.347 ms`, `backprop` `14.070 ms`.
- **Memory calibration (`calibration.json`, `g=24`):**
  - Baseline Python+Torch process RSS: `~286.6 MiB`.
  - `numpy` mode at `n=14`: peak RSS `286.80 MiB` (`delta = 0.016 MiB` vs analytical model `1.34 MiB`), comfortably below `MEM_CEILING_MB = 512 MiB`.
  - `pennylane_backprop` mode: importing PennyLane + PyTorch autograd overhead adds a ~`120 MiB` step baseline (`406.6 MiB`–`409.6 MiB` peak across `n=6..14`); incremental RSS growth from `n=6` (`407.38 MiB`) to `n=14` (`409.56 MiB`) is `~2.19 MiB` (model estimate `7.59 MiB`), well within the `512 MiB` ceiling.
- **DDQN runtime projection:** At `~170` evaluations/episode at `n=12`, estimated episode time is `~0.15 s`, putting `3,000` episodes at `~7.5 min` on a single worker.
- **Note:** `simulator_calibration` (`lambda_base`, `profit_scale_S_P`) remains `pending_phase_2_simulator` until Phase 2 implements `QaaSSimulator`.

## Phase 2: Simulator & Calibration Findings (2026-12-16)

- **Active-execution provisioning invariant:** During Gate 2 testing, `FixedProvisioner` initially allowed de-provisioning a backend while an already-dispatched job was still executing, causing `busy_slot_ticks > prov_slot_ticks` (`3.886 > 3.0` at tick 4). Enforcing in `QaaSSimulator.apply_provisioning` that any backend with in-flight executing jobs remains provisioned until completion guarantees `0 <= busy_slot_ticks <= prov_slot_ticks` and accurate provisioning cost accounting.
- **Steady calibration (`calibration.json`, `configs/scenarios/steady.yaml`):**
  - Calibrated `arrival_rate_base` (`λ_base`) = `1.85` jobs/tick (`depth_median = 75.0`).
  - Measured `steady_fcfs_utilisation` = `0.6989` (Gate 2 † target `[0.6, 0.8]`).
  - Measured `steady_eligible_arrival_frac` = `0.9397` (Gate 2 † target `[0.7, 0.95]`).
  - Measured `profit_scale_S_P` = `58.267` (`median_all_ticks` across `steady` FCFS runs; `mean_revenue_per_tick = 90.378`).
  - Measured `E_ref` = `58.058`, `E_scale` = `70.196`, derived `T_ref` = `4.06` ticks (`budgets[2].max_evals * t_eval_model / 60`).
- **Editable install macOS note:** `.venv` directory carries the macOS `UF_HIDDEN` file flag, causing Python 3.12's `site.py` to skip `.pth` files inside `.venv/lib/python3.12/site-packages/`; `pytest.ini` sets `pythonpath = src` so `make test` and `make gate-*` resolve `qrapid` directly.

## Phase 2 Post-Review Calibration & Resolution Measurements (2026-12-16)

- **Post-ADR-0002 steady calibration (`calibration.json`):** `lambda_base = 1.85`, `steady_fcfs_utilisation = 0.6986`, `steady_eligible_arrival_frac = 0.9310`, `profit_scale_S_P = 61.277` (`median_all_ticks`; `mean_revenue_per_tick = 90.963`), `E_scale = 71.498`, `E_ref = 58.505`, `T_ref = 4.06`.
- **20-trace chance-constraint calibration probe (`mixed` scenario, `val` split, `seeds = 1000..1019`, FCFS + `FixedProvisioner(level=1)`):**
  - `ChanceConfig(enabled=True, tau=0.25)`: `n_traces = 20`, `n_dispatched = 3001`, `mean_pred = 0.0182`, `mean_realised = 0.0243` (`95% Wilson CI: [0.0194, 0.0305]`), `Brier = 0.0212`.
  - `ChanceConfig(enabled=False)`: `n_traces = 20`, `n_dispatched = 4050`, `mean_pred = 0.5767`, `mean_realised = 0.5684` (`95% Wilson CI: [0.5531, 0.5836]`), `Brier = 0.0235`.
  - Note: this 20-trace val probe validates dispatched-job `p_viol` calibration and risk filtering under FCFS; full statistical calibration curves and Brier evaluation across all systems occur in Phase 10 (§16.8).
