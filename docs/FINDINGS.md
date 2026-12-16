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
