# Phase 5 Gate 5 Human Sign-off Report

- **Project:** Q-RAPID / RAQO
- **Phase:** 5 (Quantum Simulation, Policy A Routing, Resource Accounting, VQE, QAOA, Sampling, Decoding, `solve_round` Quantum Route, Static Track-A Harness)
- **Baseline Commit:** `db6eca93927c80693d957e92ff637a42b4ab4282` (`main` at Gate 4 sign-off)
- **Approved Phase 5 Implementation Commit:** `822a1c7cecf2314775dd9d80758939c15c508f74` (`phase-5: implement quantum simulation, Policy A routing, VQE, QAOA, fallback, and Track A`)
- **Gate 5 Immutable Annotated Tag:** `gate-5-green` (`0bf45e9c43a8aef4956e9862a34a5bc09ea5e6c3`) → target `822a1c7cecf2314775dd9d80758939c15c508f74`
- **Design Review & Governance:** `docs/reviews/R2_quantum_vqe.md` (`Decision: PROCEED`, Draft 6), `docs/reviews/R2_HUMAN_SIGNOFF.md`, `docs/adr/ADR-0004-phase5-quantum-engines-vqe-qaoa.md`, `docs/CONTRACT_CHANGES.md` (`CC-004`–`CC-007`), `docs/DEVIATIONS.md` (`DEV-005`–`DEV-006`), `docs/FINDINGS.md`, `docs/THREATS_TO_VALIDITY.md` (§9)
- **Independent Implementation Audit:** `docs/reviews/PHASE5_INDEPENDENT_REVIEW.md` (`REVISE` -> **`PROCEED`**; `0` BLOCKING, `0` HIGH, `0` MEDIUM, `0` open LOW findings)
- **Preserved Historical Immutable Tags:**
  - `gate-0-green`: `8b56732964b176f173a5d1ab1fade1404841e979`
  - `gate-1-green`: `c72d0b15d7641c5492d79d1b9ce0eda218dee4f6`
  - `gate-2-green`: `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`
  - `gate-2-approved`: `5cc6c24ceff523c63cf30d085865081ee217f4c8`
  - `gate-3-green`: `92bc3567a665090e818bf81fb6a026486fe4c69c`
  - `gate-4-green`: `e11d6a94f4fc1a72ee6499f7d24e5170f1a7e687` (`6464adf963989ddd719503a3ef77adcf21369be4`)
- **Decision:** **`APPROVED`**
- **Approved by:** Project owner (explicit Gate 5 approval of commit `822a1c7cecf2314775dd9d80758939c15c508f74` and tag `gate-5-green`)
- **Date:** 2026-12-16

---

## Implemented Scope Summary

- **`src/qrapid/quantum/ansatz.py`:** `GateOp`, `AnsatzSpec` (`n_params`, `depth`, `n_two_qubit`, `appended`, `to_dict`/`from_dict`), `onehot_prep_ops` / `initial_state_ops`, `initial_state` (`zero`, `hadamard`, `onehot_w`), `fixed_hea`, synthetic `degree <= 3` `device_edges("heavy_hex_like", n)` (`D3`), and validated `OptimizerDeviceSpec`.
- **`src/qrapid/quantum/resources.py`:** Single shared Policy A router `route_sequence` (bidirectional `pi`/`inv_pi`, ascending-neighbor BFS shortest path, 3 physical CNOTs/SWAP, zero end restoration), `initial_state_counts`, `circuit_counts`, `qaoa_logical_ops`, and `qaoa_gate_counts` with non-overlapping `init + body == total` accounting (`D4`, `D6-L2`).
- **`src/qrapid/quantum/engines.py`:** `FastSimEngine` (`complex128` tensordot), `PennyLaneEngine` (`default.qubit`/`lightning.qubit` parity + `value_and_grad` restricted to `default.qubit`), shared `apply_level1_noise`, `NoisyEngineWrapper` (`D2`, `H-1`, `D6-L1`), and `DensityMatrixReference` (`n <= 8`).
- **`src/qrapid/quantum/decoder.py` & `sampling.py`:** `decode_bits` (`check_allocation`), `sample_bitstrings`, `unpermute_samples`, `Candidate`, `rank_candidates`, `best_feasible`.
- **`src/qrapid/quantum/vqe.py` & `qaoa.py`:** `VQEConfig`, `VQEResult`, `QAOAResult` (`D1`), shared `run_optimization_loop` (`COBYLA`, `SPSA`, `Adam`; `ideal` and `shot` modes; `max_evals`, `time_limit_s`, rolling `patience` stopping; `+1e-12` normalization guard), `build_fast_engine_for_device` (`H-1`), `run_vqe`, and `run_qaoa` (`x` and `xy` mixers).
- **`src/qrapid/solvers/fallback.py`:** Phase 5 `route="quantum_first"` path with fixed-HEA default and `QUBIT_CAP`, `VQE_TIMEOUT`, `VQE_EXCEPTION`, `NO_FEASIBLE_CANDIDATE`, `QUALITY_GUARD`, and `NONE` branches (`CC-007`).
- **`src/qrapid/envs/instance_factory.py` & `experiments/track_a_solver_benchmark.py`:** Static Track-A generator (`A1_tiny..A5_tight`, disjoint split seeds, locked `test` guard, `D5`) and 14-comparator Track-A harness emitting reproducible `summary.json`, `config_snapshot.yaml`, `manifest.json`, and `raw/track_a_solvers.csv.gz`.

---

## Mandatory Safeguards & Carry-Forward Verification

1. Single shared `route_sequence` helper used across preparation, ansatz, QAOA cost, and XY mixer.
2. Both `pi` and `inv_pi` updated after every SWAP; propagated continuously across preparation and body.
3. Unpermuted statevector/bitstring decoding via `pi_final` verified to `< 1e-12` (`0.000e+00` observed across Cases #1–#8).
4. Each routing SWAP decomposed into `3` physical CNOTs.
5. Physical `n_1q`, `n_2q`, `routing_swaps`, and `depth` computed from routed physical sequences.
6. `apply_level1_noise` receives exact routed physical `(n_1q, n_2q)` without double-counting (`p=0` identity exact).
7. Audit findings `D6-L1`, `D6-L2`, `H-1`, and `L-1`–`L-4` verified resolved.
8. All Phase 4 carry-forwards `R-1`, `R-2`, `R-3` preserved cleanly.

---

## Observed Verification Results (Post-Final-Edit)

- `make gate-0`: `7 passed, 67 deselected` (`17.59 s`)
- `make gate-1`: `6 passed, 68 deselected` (`15.98 s`)
- `make gate-2`: `20 passed, 54 deselected` (`19.47 s`)
- `make gate-3`: `15 passed, 59 deselected` (`16.64 s`)
- `make gate-4`: `11 passed, 63 deselected` (`72.35 s`)
- `make gate-5`: `9 passed, 65 deselected` (`18.34 s`)
- `.venv/bin/python -m pytest -q -m "review" -p no:cacheprovider`: `6 passed, 68 deselected` (`14.76 s`)
- `make test`: `74 passed` (`85.34 s`)
- **Consecutive Track-A `smoke` benchmark (`seed=0`, `1,400` runs × 2 on `line`):**
  - `summary.json` SHA-256: `9eaca4ffe409908b4e91274bbbc53c3e7371bcaf1d3f131ea2c8d6de2fc7441a` (identical)
  - `config_snapshot.yaml` SHA-256: `fe83b113c17bf62104344aedb70e614e3bdab927a07835a208599b254e633ca9` (identical)

---

## Gate Decision

Phase 5 (Gate 5) is explicitly **APPROVED** (`2026-12-16`) on commit `822a1c7cecf2314775dd9d80758939c15c508f74` (`gate-5-green`). Authorization is granted solely for **Phase 6 R3 design review** (DDQN adaptive quantum ansatz controller, DESIGN ONLY); Phase 6 implementation and all Phase 6–12 stubs remain `0` bytes until R3 receives explicit human `PROCEED` approval.
