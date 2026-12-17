# Independent Technical Audit — R3 DDQN Adaptive Ansatz Design

- **Project:** Q-RAPID / RAQO
- **Review target:** `docs/reviews/R3_ddqn_adaptive_ansatz.md` (Draft 3)
- **Baseline inspected:** `main` at `465a4dc`; Phase 5 implementation at `822a1c7` / `gate-5-green`
- **Audit type:** Fresh, read-only design and interface audit
- **Auditor:** Independent review agent; no repository changes or tests performed
- **Date:** 2026-12-16
- **Recommendation:** **REVISE**
- **R3 Decision:** **PENDING** (no implementation authorization)

## Scope and Method

The auditor compared the R3 design draft with `Q_RAPID_IMPLEMENTATION_PLAN_V2.md`, the governing `AGENTS.md`, Phase 5 production interfaces in `quantum/ansatz.py`, `quantum/resources.py`, `quantum/vqe.py`, `quantum/engines.py`, and `solvers/fallback.py`, plus the current DDQN/device configuration and calibration records. The audit checked the state/action/reward definitions, Double-DQN update, masking, circuit grammar, Policy A accounting, compute claims, split hygiene, and information boundaries. It did not run tests or modify production code.

## Findings

### BLOCKING

**B-1 — Oracle-derived reward is specified as a training path.**

- **Location:** R3 §§5.3, 6, 7, and 11; especially lines 250–256, 262–269, 358–359.
- **Evidence:** `R_priv` uses `oracle_gap` to shape per-step rewards and terminal reward, and the draft describes training, checkpoints, and Gate 6 tests for that mode. The “offline ablation” label and online-controller guard do not prevent oracle information from entering the training signal.
- **Rule conflict:** `AGENTS.md` §5 prohibits benchmark-oracle information from agent inputs; the user’s authorization for this task also explicitly prohibits benchmark-oracle or locked-test-set information leaking into training. Plan §6.3 / §15.4 contemplates an R_priv ablation, but that plan provision does not override the current task’s stricter constraint.
- **Required resolution:** Remove the oracle-based training path from the Phase 6 design for this authorization, or obtain explicit governance direction on a compliant alternative before seeking R3 approval. Any changed plan contract must be documented through the repository’s ADR and contract/deviation process when authorized.

**B-2 — Exact-statevector inner optimization can influence learned transitions.**

- **Location:** R3 §B.1, lines 84–88; §B.3, lines 147–155.
- **Evidence:** For a parametrized action, inner COBYLA selects `theta_{k+1}` by the best *ideal-mode energy* observed. The selected parameters then determine the next shot-based observation and reward. Thus exact expectation evaluations influence the experience used to train DDQN even if the exact value is not directly included in the state vector.
- **Rule conflict:** `AGENTS.md` §5 says exact statevector quantities must not reach any agent input. The draft’s direct feature whitelist does not resolve this indirect channel into subsequent observations/rewards.
- **Required resolution:** Specify an inner objective based only on permitted shot estimates, or document a narrowly defined permitted computation boundary and obtain approval before implementation. The current draft does not establish such a boundary.

### HIGH

**H-1 — Initial observation fields are sentinels, not shot estimates.**

- **Location:** R3 §B.1, lines 74–78; §B.2, lines 131–145.
- **Evidence:** The pre-sampling state sets `e_norm_est = e_norm_best_est = 1.0`, `p_feas_est = 0.0`, and entropy to zero, then includes these fields in the state vector. Those values are not estimates derived from shots. The draft does not define a separate “estimate unavailable” encoding or show why sentinels satisfy the information rule.
- **Required resolution:** Define explicit pre-measurement feature semantics that do not present fabricated/sentinel values as shot estimates, and specify how reward deltas are initialized consistently.

**H-2 — Observation-space contract conflicts with the normative plan without a complete governance resolution.**

- **Location:** R3-D7 and §7, lines 283–284 and 330–331; plan §14.9 (`Box(-1.0, 1.0, (48,), float32)`).
- **Evidence:** R3 changes the observation space to an unbounded Box because some features can exceed one (`p2q*100`, `p1q*1000`, routed depth/count divided by `K`, and slack-bit count). That is a reasonable incompatibility to raise, but it conflicts with the plan’s binding interface. The draft mentions `CC-008` but does not identify an ADR, and its later contract-change list conflates `R3-D5` signature additions with the observation-space change.
- **Required resolution:** Choose and justify clipping/rescaling or an approved changed contract, and identify the required ADR plus matching contract-change record. Do not treat the current draft choice as already approved.

**H-3 — Validation checkpoint selection and curriculum advancement use inconsistent metrics.**

- **Location:** R3 §6, lines 266 and 268; §8, lines 296–302; plan §15.4.
- **Evidence:** Curriculum advancement is based on validation mean `norm_gap`; the draft says checkpoint selection uses validation `q̂`; the manifest records `val_norm_gap`. Plan §15.4 specifies selecting the checkpoint by best validation `q̂`-adjusted return. These are not equivalent objectives, and the R3 draft provides no tie-break rule reconciling them.
- **Required resolution:** State the distinct rule for stage advancement and checkpoint selection, define the metric and tie-break consistently with the plan, and record the chosen validation protocol before training.

### MEDIUM

**M-1 — Runtime estimates are partly extrapolated without a supporting workload model.**

- **Location:** R3 §8, lines 296–305; `calibration.json`.
- **Evidence:** The calibration contains a 170-evaluation episode estimate at `n=12` and a derived 0.1499 s/episode / 7.49 min per 3,000 episodes. The draft’s separate standard projection assumes mean `<85` evaluations per episode and gives 2.5–8 minutes; no measured curriculum distribution or derivation supports that reduction. `~2–5 ms/episode` neural updates and the end-to-end profile durations are also projections, not measurements.
- **Required resolution:** Label all unmeasured ranges as projections and show the episode/evaluation mix assumptions. Measure end-to-end runtime during the authorized Gate 6 work before describing those values as established performance.

**M-2 — Deployment safety exits and training episode termination are not fully distinguished.**

- **Location:** R3 §B.1, lines 89–96; §7 CircuitController contract.
- **Evidence:** The draft declares every listed stopping condition `terminated=True, truncated=False`, while wall-clock safety is out-of-band and exception behavior is left implicit. Training terminals and deployment safety aborts may need different bootstrapping/logging semantics; the interface does not specify how exceptions, real-time safety exits, or budget timeout are represented.
- **Required resolution:** Define the training transition semantics separately from deployment abort/fallback behavior, including whether a safety abort is stored as terminal or truncated and what reward/mask is emitted.

## Independently Verified Items

- **Action-table size:** Correct under the stated maximum of 91 allowed edges: `4 + 3×14 + 2×91 = 228 ≤ A_MAX=256`. The `n=6,9,12` complete-graph sizes `52,103,172` also follow from the canonical layout.
- **Mask completeness:** The R3 safeguard that prevents consuming the final pre-parameterized slot with an entangler, together with at least one rotation action per qubit, supports a non-empty legal-action mask for the stated reachable-state assumptions. It is an R3 design addition and needs Gate 6 verification.
- **Replay memory:** The listed fields total `912` bytes per transition; `50,000` entries use `45,600,000` bytes, approximately `43.49 MiB`.
- **Episode profile counts:** `100 / 3,000 / 8,000` DDQN episodes match plan §16.1.
- **Phase 5 controller integration:** `solve_round` calls `controller.design(qp, budget, opt_dev, design_rng)` and passes `theta_warm` to `run_vqe`; `run_vqe` accepts a real 1-D `theta0` with adequate length and computes counts with the supplied device. The proposed return shape is compatible at the hook level.
- **Policy A resources and logical sampling:** `circuit_counts` routes preparation and body continuously, passing the preparation final mapping into body routing and returning physical counts/depth. Phase 5 engines apply logical operations in logical wire order and `sample_bitstrings` yields MSB-first logical variable bitstrings, so direct `decode_bits` is consistent with the implemented simulation path; do not apply a second `pi_final` permutation there.
- **Resource limits:** Training to `n ≤ 12`, keeping the hard cap at 14, and using CPU `FastSimEngine` are consistent with repository constants. Replay memory is modest relative to 16 GB; wall-clock feasibility remains a projection until end-to-end training is measured.
- **Split hygiene:** The plan’s Track-A instance factory uses split-specific derived seed streams, and the R3 draft proposes train-only instance generation and held-out OOD devices. The reviewer found no evidence of a test set intentionally used for fitting in the proposed protocol, but the explicit `unlock_test=True` exception must not be reachable from the training path.

## Disposition

**REVISE — do not approve R3 yet.** Resolve B-1 and B-2 and the high-severity interface/protocol inconsistencies, then request another independent audit. R3 remains **PENDING**. Phase 6 implementation remains unauthorized. No tests were run, and no Phase 5 or Phase 6 production files were changed.
