# Threats to Validity

This document is seeded in Phase 1 from `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` §8.4 and §18, and is updated in every subsequent phase.

## 1. Noise Model: Simplified vs. Derived Declaration (§8.4)

| Component | Status |
|---|---|
| Error-rate magnitudes, drift parameters, price and queue processes | synthetic |
| Fidelity = product of per-gate survival | standard first-order approximation, simplified |
| Routing overhead `ρ_j` | heuristic proxy for transpilation |
| Global depolarising + readout (Level 1) | simplified; validated against Level 2 on `n ≤ 8` only |
| Shot noise | derived (binomial) |
| Gate-set factor `κ_g` | synthetic |
| Nothing in the model is measured from vendor hardware | — |

## 2. Construct Validity (§18.1)

1. **Synthetic backends and noise.** All parameters are synthetic (§8.1). *Mitigation:* provenance labels; sensitivity sweeps over noise, price and queue parameters; no hardware claims. *Measured by:* §16.5, §16.6.
2. **Simplified fidelity and routing models.** Product-of-survival fidelity and a routing-overhead proxy replace transpilation. *Mitigation:* declared in §8.4; relative comparisons only. *Measured by:* §16.6.
3. **Global-depolarising optimiser noise (Level 1).** May not rank ansatzes as real hardware would. *Mitigation:* Level-2 validation for `n ≤ 8` and reported error (§16.6b); noise-adaptivity claims are conditional on the model. *Measured by:* §16.6b (`study_noise_adaptivity.py`).
4. **Modelled optimiser latency.** Derived from synthetic constants, not hardware. *Mitigation:* `×0.25 / ×1 / ×4` sensitivity; laptop wall-clock reported separately and never as speed evidence. *Measured by:* §16.5, §16.9.
5. **Ideal-mode VQE objective.** Analytic energies are not what a QPU provides. *Mitigation:* `shot` mode sensitivity; final sampling always uses finite shots; DDQN uses shot estimates. *Measured by:* §16.5.

## 3. Internal Validity (§18.2)

6. **Oracle/privileged information.** Oracle optima (brute force / CP-SAT) are used for evaluation labels, metrics and environment-side construction of surrogate outcomes (§15.2) — never as agent inputs. *Mitigation:* `ObservableState` as sole observation input; invariance tests; static/runtime leak audit (`scripts/verify_no_leakage.py`); `R_priv` flagged and excluded from online use and from main tables. *Measured by:* Gates 6–7, §17.5.
7. **Surrogate fidelity.** A policy may exploit surrogate error. *Mitigation:* real VQE for all reported numbers; uncertainty-aware pessimistic sampling; shift detection; recalibration; real-mode validation with a rejection threshold; sim-to-real gap report. *Measured by:* §16.7 (`study_surrogate_validity.py`).
8. **Hyper-parameter tuning.** Done on validation only; test touched once after a hashed freeze. *Measured by:* Gate 10, `splits.py`.
9. **Penalty and weight choices.** Defaults (`κ = 2`, presets) are hand-set; the feasible-optimum Lemma holds only for the pairwise-capacity mode. *Mitigation:* sensitivity analyses; slack mode verified by brute force; offline tuner never used online. *Measured by:* Gate 3, §16.5 (`study_penalty_weight_sensitivity.py`).
10. **Eligibility pruning (`≤ 3` options per job) and windowing (`≤ 4` jobs).** Change the problem. *Mitigation:* pruning/skip rates logged; `cpsat_window` and `cpsat_full_queue` references. *Measured by:* §16.4.
11. **Independence assumption in `p_viol`.** *Mitigation:* Brier score and reliability curves. *Measured by:* §16.8.

## 4. External Validity (§18.3)

12. **Instance size `≤ 14` qubits** and a four-backend catalogue; results do not extrapolate to production scale. The OOD-topology split probes 3–6 backends only. *Measured by:* §16.1, §16.3, E2 OOD tests.
13. **Single simulator family.** Findings apply to this simulator's dynamics.
14. **Classical simulation of quantum circuits.** No claim about quantum hardware performance or scaling beyond the simulated range.

## 5. Statistical Conclusion Validity (§18.4)

15. **Limited number of configurations per split** (`standard`: 48 test traces) ⇒ limited power; per-family inference is descriptive. *Mitigation:* paired design, bootstrap CIs, effect sizes, pre-registered smallest effect of interest, Holm correction; `full` profile if time budget allows. *Measured by:* §16.1, §17.3.
16. **Pseudo-replication across training seeds.** *Mitigation:* trace-level unit of analysis, per-training-seed replication, sign-agreement rule (§17.3). *Measured by:* `aggregate_and_plot.py`.
17. **Multiple comparisons.** Pre-registered families with Holm–Bonferroni; exploratory results labelled exploratory. *Measured by:* §17.3, `statistics.csv`.
18. **Non-determinism sources** (BLAS threading, CP-SAT multi-threading). *Mitigation:* single-threaded CP-SAT in benchmarks, deterministic torch settings, determinism integration test. *Measured by:* `test_determinism.py`, Gate 8.

## 6. Phase 2 Updates

- **Experimental modelling defaults (`ADR-0001`, `DEV-001`):** `refund_fraction` (`ρ_ref = 0.5`), `energy_price = 0.10`, and `job_mix.depth_median = 75.0` are configurable experimental modelling assumptions (not prescribed numerically by V2) and will be evaluated in sensitivity analyses.
- **Provenance & simulator replay:** All parameters in `catalog_default.yaml` and `catalog_ood_topologies.yaml` carry `provenance: synthetic`, verified by `validate_provenance`. All systems replay pre-generated `ScenarioTrace` files verified by SHA-256 `content_hash`.
- **Fidelity & external-load modelling assumptions (`ADR-0002`, `DEV-002`):** Planning and execution share the §8.2 fidelity convention (`n_1q` unscaled by `ρ_j`, `n_2q` scaled by `κ_g · ρ_j`). External load (`ext_load`) is partitioned into chunked slot work (`_ext_slot_free_at`) draining at `spec.slots` rate; chunking is an approximation to individual external job durations because `ScenarioTrace.ext_load` stores per-tick aggregate work `(T, M)`. Expiry checks nominal (`price_mult = 1.0`, `τ = 1.0`) cost and completion time rather than worst-case execution or shock prices.

## 7. Pre-Phase 3 (R1) QUBO / Ising Limitations

- **Workload- and catalogue-dependence of `E_ref`:** `E_ref = 58.5049` (`calibration.json`) is measured in synthetic model energy units (`exec_s × energy_per_s`) on `catalog_default.yaml` and `steady.yaml` (`seeds = 100..104`). Using a stale `E_ref` on an altered catalogue or energy scale silently rescales `γ_eff = γ / E_ref` relative to `defer_cost >= 1.0`. *Mitigation:* Freeze the `train`-calibrated shared `E_ref` across evaluation splits for a given system, allow explicit `defer_inputs["E_ref"]` overrides, and raise `ContractError` on missing, bool, zero, negative, or non-finite values (never hardcode `58.5049`).
- **Conditional (non-universal) slack-mode penalty guarantee:** In slack mode, global feasible-optimum preservation at `κ = 2.0` holds conditionally on `(1) allow_defer = True`, `(2) 0 ≤ cost_vec ≤ c_max`, `(3) integer q_i ≥ 1, Q_j ≥ 0`, `(4) L_j = ceil(log2(Q_j + 1))`, `(5) κ_A, κ_B > 1`, and `(6) no active global_budget`. It **fails** globally when `global_budget` binds (`global_budget_mode = "decoder"`), when `allow_defer = False` (chain displacement counterexamples), or when `κ ≤ 1`.
- **Infeasible local traps, plateaus, and VQE/QAOA convergence:** Even when assumptions (1)–(6) guarantee global optimality over `{0, 1}^n`, V2 §5.6's single-flip descent lemma fails in slack mode (`q ≥ 2` creates strict 1-flip infeasible local minima; `q = 1` creates 1-flip infeasible plateaus), and feasible `x` is slack-consistent on only `1` of `2^{Σ L_j}` slack assignments. Therefore a global-optimum guarantee over bitstrings does **not** guarantee that finite-budget VQE/QAOA (`max_evals`, `K_MAX_GATES`), local search, or shot-mode optimization will locate the feasible optimum. *Mitigation:* Track and report `p_alloc_feas`, `p_qubo_consistent`, and fallback rates separately per V2 §5.8, validate slack mode empirically in Gate 3, and record all trap/failure frequencies in `docs/FINDINGS.md`.

## 8. Phase 4 Classical Solvers & Windowing Limitations (`ADR-0003`)

- **Conservative `×1e6` CP-SAT `global_budget` rounding:** Using `ceil(client_cost * 1e6 - 1e-12)` vs `floor(global_budget * 1e6 + 1e-12)` guarantees CP-SAT never relaxes the unscaled float budget (`<= global_budget + 1e-12`), at the cost of rejecting solutions within `<= 1e-6` per job below the exact float boundary (`DEV-003`).
- **Deterministic zero modelled delay for classical CP-SAT/greedy dispatch:** CP-SAT CPU wall time (`~1–5 ms`) is negligible relative to `60 s` ticks (`§7.6`) and set to `dispatch_delay_ticks = 0.0` inside simulator execution to preserve bit-for-bit classical determinism (`§15.5`), while measured CPU wall time is logged separately in `laptop_wall_s` and `modelled_latency_s`.
- **Window-vs-full-queue comparison caveat:** Queue-level dominance `cpsat_full_queue <= cpsat_window` holds over `QueueObj = alloc.objective + sum_{outside} defer_cost` (with consistent eligibility pruning and `|Q| <= 16`), whereas comparing unpadded `alloc.objective` over different job subsets conflates deferred unwindowed work (`D-9`).

## 9. Phase 5 Simulation, Routing & Level-1 Noise Limitations (`ADR-0004`)

- **Ideal-mode training vs finite-shot evaluation:** In baseline runs (`VQEConfig.mode = "ideal"`), `run_vqe` and `run_qaoa` optimize exact statevector expectations $\langle\psi(\theta)|H_P|\psi(\theta)\rangle$ and apply finite shots (`shots_final`) only at final candidate sampling. Noise in gradient-free/gradient optimization loops is examined separately via `mode = "shot"` (`shots_in_loop = 256`).
- **Level-1 global depolarising approximation error (`n <= 8` validation):** `NoisyEngineWrapper` applies uniform depolarising decay $\lambda = (1 - p_{1q})^{n_{1q}}(1 - p_{2q})^{n_{2q}}$ plus symmetric per-qubit readout flips rather than coherent crosstalk or gate-dependent Kraus noise. Across 50 random `line`/`ring`/`grid` circuits (`n in {4, 6}`, `p1q=0.001, p2q=0.02, p_ro=0.01`) vs `DensityMatrixReference`, observed total-variation distance was `mean TV = 0.0489`, `max TV = 0.1131`, and `mean |Δp_alloc_feas| (n=4) = 0.0020`. Level-1 rankings need not mirror real hardware noise channels.
- **Policy A dynamic routing and `onehot_w` limitations:** Policy A (`route_sequence`) uses deterministic ascending-neighbor BFS shortest paths without lookahead or end-of-circuit permutation restoration, giving exact routed counts for the executed SWAP decomposition without claiming optimal compiler synthesis. Moreover, `onehot_w` and QAOA's `xy` mixer constrain assignment one-hot feasibility only and can still violate capacity, global budget, and slack consistency (`mean p_alloc_feas = 0.4185` on Track-A `smoke` `qaoa_xy_p1`).
- **CPU simulation timings vs physical QPU performance:** `FastSimEngine` and `PennyLaneEngine` CPU runtimes on the MacBook Air M2 (`2.065 ms/eval` at `n = 14`, Track-A `smoke` ~`123 s` for `1,400` runs) quantify classical simulation cost only and must never be cited as hardware speed or quantum advantage (`§17.4`).
