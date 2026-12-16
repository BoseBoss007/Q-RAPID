# Independent Technical Audit Report — Phase 5 Implementation

- **Phase:** 5 (Quantum Simulation, Policy A Routing, Resource Accounting, VQE, QAOA, Sampling, Decoding, `solve_round` Quantum Route, Static Track-A Harness)
- **Authoritative Specifications:** `Q_RAPID_IMPLEMENTATION_PLAN_V2.md`, `docs/reviews/R2_quantum_vqe.md` (Draft 6, `Decision: PROCEED`), `docs/reviews/R2_HUMAN_SIGNOFF.md`, `docs/adr/ADR-0004-phase5-quantum-engines-vqe-qaoa.md`
- **Audit Subagent:** `research` (`15ea45b5-3231-44cb-ba88-643bf15fb7b5`), strictly read-only
- **Date:** 2026-12-16
- **Review Progression:**
  - **Round 1:** **`REVISE`** (`1` `HIGH`: `H-1`; `4` `LOW`: `L-1`–`L-4`; `0` `BLOCKING`/`MEDIUM`)
  - **Round 2:** **`PROCEED`** (`H-1` and `L-1`–`L-4` verified resolved; `0` `BLOCKING`, `0` `HIGH`, `0` `MEDIUM`, `0` open `LOW` findings)

---

## 1. Repository, Governance & Stub Isolation Checks

1. **Historical baseline & tags preserved:** `main` starts cleanly from `db6eca93927c80693d957e92ff637a42b4ab4282`; historical annotated tags `gate-0-green`, `gate-1-green`, `gate-2-green`, `gate-2-approved`, `gate-3-green`, and `gate-4-green` remain untouched.
2. **Phase 6–12 stub isolation:** Verified all Phase 6–12 implementation stubs (`agents/{__init__,circuit_controller,ddqn,features,ppo_train,rewards}.py`, `envs/{circuit_env,qaas_env}.py`, `surrogate/*`, `raqo/*`, `api/*`, `extensions/*`, `tracking/*`, `experiments/{train_*,study_*,ext_*}.py`) remain strictly `0` bytes.
3. **Contracts & carry-forwards:** `CC-004`–`CC-007` (`docs/CONTRACT_CHANGES.md`), `DEV-005`–`DEV-006` (`docs/DEVIATIONS.md`), and `ADR-0004` match production signatures identically; Phase 4 carry-forwards `R-1`, `R-2`, `R-3` remain preserved without altering Phase 0–4 production logic or weakening Phase 0–4 invariants.

---

## 2. Independent Technical & Safeguard Verification

1. **Policy A Dynamic Routing (`src/qrapid/quantum/resources.py`):**
   - Single shared `route_sequence` helper used identically across `initial_state_counts`, `circuit_counts`, `qaoa_gate_counts`, and `DensityMatrixReference.probs`.
   - Verified continuous `pi`/`inv_pi` propagation from `prep_ops` through `body_ops`, ascending-neighbor BFS lexicographical shortest-path selection, 3-CNOT SWAP decomposition, zero restoration, and measurement/statevector permutation decoding via `pi_final`.
   - Verified all 8 Gate 5 Policy A routing/unitary-equivalence tests (`< 1e-12`, global phase `0`).
2. **Initial-State Preparation & Level-1/Level-2 Noise (`ansatz.py`, `engines.py`, `qaoa.py`):**
   - Verified `{H}` and `{RY, CNOT}` `onehot_prep_ops` statevectors and gate counts (`m=1..8`, `max_diff <= 1.665e-16`), and non-overlapping `init + body == total` accounting (`D6-L1`, `D6-L2` resolved).
   - Verified `NoisyEngineWrapper` and `run_qaoa` pass exact Policy A physical counts `(n_1q, n_2q)` into shared `apply_level1_noise` with `0.0` diff at `p=0` and monotonic depolarising decay under nonzero noise.
   - Verified `DensityMatrixReference` (`n <= 8` enforced) partial-trace depolarising formulas match explicit Kronecker Pauli-sum Kraus channels (`< 1e-14`), and 50-case Level-1 vs Level-2 TV (`mean = 0.0489`, `max = 0.1131`) is recorded honestly in `docs/FINDINGS.md`.
3. **Engines, VQE, QAOA, Fallback & Track A:**
   - Verified 100-case `FastSimEngine` <-> `PennyLaneEngine` parity (`< 1e-9` for `n in {4, 8, 12}`), `default.qubit`-only `adam` backprop guard, `QAOAResult` (`D1`), stopping rules (`max_evals`, `time_limit_s`, rolling `patience`), `+1e-12` normalization guard, `decode_bits` <-> `check_allocation` equivalence, all `solve_round` `quantum_first` branches, and disjoint Track-A `instance_factory.py` + reproducible `track_a_solver_benchmark.py`.

---

## 3. Round-1 Findings & Round-2 Resolution

| ID | Severity | Location | Round-1 Finding | Round-2 Resolution Verification |
|---|---|---|---|---|
| **H-1** | HIGH | `vqe.py:240-349` | `build_fast_engine_for_device` returned bare `FastSimEngine` at `noise_level=0`, causing `run_vqe` to pass `device=None` and report `all_to_all` `routing_swaps=0` on `grid` `onehot_w`. | **RESOLVED:** `build_fast_engine_for_device` always wraps with `NoisyEngineWrapper` when `device is not None`, and `run_vqe` accepts optional `*, device=None`. Verified across `A1_tiny..A5_tight` on `grid` + new regression test (`test_phase5_quantum_engines_vqe.py:611-634`). |
| **L-1** | LOW | `docs/THREATS_TO_VALIDITY.md` | Missing Phase 5 threats section. | **RESOLVED:** Added Section 9 covering ideal vs shot optimization, Level-1 vs Level-2 TV error, Policy A scope, and CPU timings (`lines 65-70`). |
| **L-2** | LOW | `resources.py:167-169`, `engines.py:132-157` | Missing 2Q gate-kind check in `route_sequence` and arity/distinctness checks in `execute_concrete_ops`. | **RESOLVED:** Enforced `_TWO_QUBIT_KINDS` and 1Q/2Q arity + `wires[0] != wires[1]` validation with `ContractError` regression checks. |
| **L-3** | LOW | `vqe.py:96-99`, `ansatz.py:237-238`, `resources.py:140` | Missing finiteness/bounds on `init_scale`/`adam_lr`, `qp.n` check in `n_two_qubit`, and non-bool `init_pi` check. | **RESOLVED:** All three validation guards added and verified. |
| **L-4** | LOW | `tests/test_phase5_quantum_engines_vqe.py:768-779` | Redundant dead `monkeypatch.setattr` line. | **RESOLVED:** Cleaned up. |

---

## 4. Final Disposition

- **Independent Disposition:** **`PROCEED`** (`0` BLOCKING, `0` HIGH, `0` MEDIUM, `0` remaining LOW findings).
- **Verified Post-Fix Suites:** `make gate-5` (`9 passed`), `make test` (`74 passed`).
