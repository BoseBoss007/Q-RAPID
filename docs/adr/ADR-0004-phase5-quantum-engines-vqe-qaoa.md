# ADR-0004: Phase 5 Quantum Simulation, Policy A Routing, VQE, and QAOA Contracts

- **Date:** 2026-12-16
- **Status:** Approved (`R2_HUMAN_SIGNOFF.md`, Decisions `D1`–`D5` and Policy A Dynamic Routing)
- **Phase:** 5 (Quantum Simulation, VQE, QAOA, Sampling, Decoding, Track-A Benchmark)

## Context

Implementing Phase 5 strictly from `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` (§§5.8–5.9, §6.4, §8.3, §9.2–9.4, §10.3, §14.6–14.8, §16.2, §20 Gate 5) uncovered five interface/modelling tensions and one routing/state-prep accounting mismatch that required explicit resolution prior to implementation.

## Decisions

1. **`D1` — Dedicated `QAOAResult` Structural Peer (`quantum/qaoa.py`):**
   - `VQEResult` (§14.8) requires a non-optional `spec: AnsatzSpec`. QAOA optimizes a problem-dependent phase-separation unitary whose gate counts come from `qaoa_gate_counts(...)`, not `fixed_hea`.
   - Resolution: Introduce `QAOAResult` matching the `13` shared non-`spec` fields of `VQEResult` (`theta, energy_trace, best_energy, best_energy_norm, probs, samples, n_evals, laptop_wall_s, converged, timed_out, p_alloc_feas, p_qubo_consistent, counts`) plus `(p, mixer, device, spec: AnsatzSpec | None = None)`, keeping `VQEResult.spec` strictly non-optional.

2. **`D2` — `PennyLaneEngine.value_and_grad`, `adam`, & `NoisyEngineWrapper` (`quantum/engines.py`):**
   - `PennyLaneEngine.value_and_grad(spec, theta, e_diag, *, init_state=None)` accepts optional validated `init_state` (defaulting to `zero`/`hadamard` from `spec.init`, raising `ContractError` for `onehot_w` when omitted), requires `self.device == "default.qubit"` (`pennylane-lightning==0.45.0` does not support PyTorch `backprop`), and restricts `adam` to `PennyLaneEngine("default.qubit")` + `mode="ideal"` + `noise_level == 0`.
   - `NoisyEngineWrapper(inner_engine, device, *, qp=None, init_n_1q=None, init_n_2q=None)` obtains exact `(n_1q, n_2q)` from `circuit_counts` when `qp is not None` or `spec.init in ("zero", "hadamard")`, and combines explicit `(init_n_1q, init_n_2q)` with `circuit_counts(AnsatzSpec(spec.n_qubits, "zero", spec.ops), None, device=device)` body counts when `spec.init == "onehot_w"` and `qp is None` (`D6-L1`).

3. **`D3` — Synthetic `degree <= 3` `heavy_hex_like` Topology (`quantum/ansatz.py`):**
   - Phase 2 `envs/noise.py:62-67` (`topology_edge_count`) uses step-4 bridges `(i, i+4)` causing degree `4` on shared bridge nodes.
   - Phase 5 `device_edges("heavy_hex_like", n)` builds synthetic `degree <= 3` hardware couplings via backbone path edges `(q, q+1)` plus disjoint bridges `(8k, 8k+4)` and `(8k+2, 8k+6)`. Phase 2 `envs/noise.py` is left unchanged.

4. **`D4` — Policy A Dynamic Routing & Exact Initial-State Preparation Accounting (`quantum/resources.py`):**
   - **Policy A Dynamic Mapping (`route_sequence`):** Unifies preparation, VQE ansatz, QAOA cost unitary, and QAOA XY mixer under one deterministic router (`D6-L2`) tracking `pi[logical] -> physical` and `inv_pi[physical] -> logical` continuously from `prep_ops` through `body_ops`, breaking equal-length shortest-path ties via ascending-neighbor BFS, decomposing every SWAP into `3` physical CNOTs, and unpermuting output states/samples via `pi_final` without end restoration. Replaces V2 §14.7 `line 1300`'s stale static sum `sum (d(u, v) - 1)` so `routing_swaps`, `n_2q`, and `depth` are exact physical counts of the routed sequence.
   - **Preparation circuits:** `zero` = `()`, `hadamard` = `[H(q)]` (`n` 1Q), `onehot_w` = primitive `{RY, CNOT}` cascade `onehot_prep_ops` (`init_n_1q = sum_{m=1} 1 + sum_{m>=2} 2(m-1)`, `init_ideal_n_2q = sum_{m>=2} (2m-3)`), reconciling V2 §§8.3/14.7's abstract `sum_g (m_g - 1)` step cost (`W_3` 2-CNOT max fidelity = `0.87268`).
   - **Level-1 noise parity:** Both `NoisyEngineWrapper` and `run_qaoa` pass exact routed physical `(n_1q, n_2q)` (`init + body`, zero double-counting) to `apply_level1_noise`.
   - **Safeguards:** `qaoa_gate_counts(..., *, qp=None, job_groups=None)` requires `qp`/`job_groups` when `mixer="xy"`; `"CRY"` execution raises `ContractError` until Phase 11 E1; `best_energy_norm` guards degeneracy via `(E - e_lb)/(max(0.0, e_ub - e_lb) + 1e-12)`.

5. **`D5` — Static Track-A Scope & `solve_round` Phase 5 Activation (`envs/instance_factory.py`, `solvers/fallback.py`):**
   - Implements static `instance_factory.py` (`A1_tiny..A5_tight`) and `experiments/track_a_solver_benchmark.py` in Phase 5 while leaving Phase 6 RL (`circuit_env.py`, `ddqn.py`, etc.) at `0` bytes.
   - Activates `solve_round(route="quantum_first")` steps 3–10 for fixed HEA (`controller=None` defaults to `fixed_hea`), superseding Phase 4's placeholder `NotImplementedError` and pre-Phase-5 fallback import assertion in `tests/test_phase4_classical_solvers.py` (`lines 469, 696`) while preserving `mode="surrogate"` `NotImplementedError`, all classical/qubit-cap invariants, and Phase 6–12 import isolation across all modules.
