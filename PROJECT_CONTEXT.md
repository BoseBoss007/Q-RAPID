# Q-RAPID / RAQO — Project Context and Claude Code Handoff

**Prepared:** 16 December 2026  
**Purpose:** Transfer the research, architecture, implementation history, mathematical decisions, governance rules, and current authorization boundary into VS Code with Claude Code.

> This handoff is based on the project history and repository-understanding report supplied in ChatGPT. The checked-out repository is the source of truth for current code and exact document contents. Claude must inspect the repository before acting and must not assume this handoff overrides `AGENTS.md`, the V2 plan, approved ADRs, or signed-off reviews.

## 1. Project identity and research objective

**Project:** Q-RAPID  
**Full title:** Reinforcement Learning-Based Adaptive Quantum Optimization for Resource Allocation in Quantum Cloud Environments  
**Architecture/control-plane name:** RAQO

This is an M.Tech CSE research project investigating hybrid classical–quantum resource allocation for quantum-cloud environments. It combines QaaS workload/backend simulation, classical allocation, QUBO/Ising, classical optimization/fallback, VQE/QAOA, and reinforcement-learning layers. The planned hierarchy includes PPO for high-level orchestration and DDQN for adaptive quantum ansatz construction.

Do not claim quantum advantage, hardware validation, or quantum superiority based on simulator timings. Distinguish measured values from estimates and projections.

## 2. Development environment

- Primary machine: MacBook Air M2, Apple Silicon, 16 GB RAM.
- Local development is CPU-only. Do not assume CUDA or a discrete GPU.
- Phase 0 reported Python 3.12 on arm64.
- Phase 5 hard cap: 14 qubits overall; training-loop cap: 12, as reported in the plan.
- Repository path reported by Codex: `/Users/ramit071/Documents/Q-RAPID`. Confirm the actual VS Code workspace path.

## 3. Authoritative sources and precedence

Before acting, inspect:
1. `AGENTS.md` — governing repository instructions.
2. `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` — authoritative phase plan.
3. Approved ADRs, especially `docs/adr/ADR-0004-phase5-quantum-engines-vqe-qaoa.md`.
4. `docs/CONTRACT_CHANGES.md`, `docs/DEVIATIONS.md`, `docs/FINDINGS.md`, `docs/THREATS_TO_VALIDITY.md`, blockers and calibration/configuration records.
5. Design reviews, independent audits and human sign-offs under `docs/reviews/`.
6. Actual source code, tests, configs and experiment outputs.

Do not silently resolve conflicts. `AGENTS.md`, approved governance records, explicit human approvals, V2 and actual production interfaces must be checked together. This handoff is not permission to change contracts.

## 4. Repository and Git checkpoint reported by Codex

The repository understanding report supplied by the user stated:
- Path: `/Users/ramit071/Documents/Q-RAPID`
- Branch: `main`
- HEAD: `465a4dc` — `docs: record human Gate 5 approval for 822a1c7`
- HEAD matched `origin/main`.
- One untracked file: `docs/reviews/R3_ddqn_adaptive_ansatz.md`.
- No staged changes.
- `PROJECT_CONTEXT.md` was absent.
- Gate 0–5 commits/tags were present.
- Phase 6 DDQN target files were zero-byte stubs.
- Codex performed read-only inspection; it did not run tests or benchmarks.

Re-check status, HEAD, upstream, tags and files in the current workspace. Do not assume this state is still current.

### Phase 5 Git references
- Implementation commit: `822a1c7cecf2314775dd9d80758939c15c508f74`
- Message: `phase-5: implement quantum simulation, Policy A routing, VQE, QAOA, fallback, and Track A`
- Annotated tag: `gate-5-green`
- Tag object reported: `0bf45e9c43a8aef4956e9862a34a5bc09ea5e6c3`
- Tag points to `822a1c7...`.
- Human approval recorded in `465a4dc` — `docs: record human Gate 5 approval for 822a1c7`.

Never move, overwrite, delete or recreate historical gate tags.

## 5. Architecture overview

### QaaS simulation and orchestration
Reported package areas: `core/`, `envs/`, `baselines/`, `eval/`.
Responsibilities: configuration, constants, seeding, manifests/provenance, workload/backend simulation, trace generation, split management, observations/`ObservableState`, scheduler baselines.

### Allocation optimization
Reported areas: `allocation/`, `quantum/qubo.py`, `quantum/ising.py`, `solvers/`.
Responsibilities: assignment/resource allocation, eligibility, feasibility, cost construction, QUBO/Ising, CP-SAT, greedy/local search, sampling/oracle baselines, fallback.

### Quantum circuit optimization
Reported areas: `quantum/ansatz.py`, `quantum/resources.py`, `quantum/engines.py`, `quantum/vqe.py`, `quantum/qaoa.py`, plus sampling/decoding and fallback.
Responsibilities: circuit representation/preparation, topology-aware routing/resource accounting, simulation/noise, VQE/QAOA, sampling, candidate ranking and classical fallback.

### Later RL layers
Planned: PPO high-level QaaS orchestration and DDQN adaptive ansatz/circuit construction, followed by later integration and evaluation phases. Phase-gated; files/stubs do not authorize implementation.

## 6. Mathematical and scientific foundations

### Allocation model
The allocation problem assigns jobs to backends/resources, optionally defers jobs, and respects eligibility, backend capacity and optional global budget. Reported variables include assignment `x_ij`, backend-use `y_j`, and defer `z_i`. Exact definitions, objective coefficients and constraints must be read from V2 §§9–10 and approved R1 reviews; do not reconstruct or invent them from this summary.

### QUBO/Ising conventions
- Assignment variables use MSB-first ordering.
- Spin mapping: `x = (1 - Z)/2`.
- Physics calculations use `float64`.
- QUBO-to-Ising mapping has golden-vector checks.
- Slack-encoded capacity has documented limitations; do not generalize pairwise-mode feasibility lemmas to slack mode.
- R1 safeguards include strict binary validation (no silent `uint8` truncation/wrap), consistent `global_budget` validation, rejecting unsupported lower-triangular QUBO input, strict integer validation with valid NumPy integer support, and reproducible probes.

### Solver/evaluation conventions
Phase 4 includes CP-SAT with integer-scaled objective and conservative budget rounding, greedy/local search/random sampling/bounded brute force, fallback, statistical metrics, and S1/M1 workflows. Benchmark oracle information is for permitted evaluation/reference only; it must not leak into agent inputs or training. Follow `AGENTS.md` and the stricter current authorization below.

### VQE/QAOA
Phase 5 supports VQE, QAOA X/XY mixers, initial-state preparation, simulation engines, noise, ideal/shot modes as defined in the approved design, sampling, decoding, candidate ranking, feasibility checks and classical fallback.

VQE minimizes Hamiltonian expectation. Low energy alone is not allocation quality: feasibility probability, QUBO consistency, best feasible sampled allocation and optimality gap are reported separately.

### Policy A dynamic routing — authoritative
Policy A applies across preparation, VQE ansatz, QAOA cost, XY mixer, physical resource accounting and Level-1 noise.

- Maintain bidirectional `pi[logical] -> physical` and `inv_pi[physical] -> logical`.
- Start with identity mapping.
- Route sequentially through preparation and body with the evolving mapping.
- Use deterministic shortest-path BFS with ascending-sorted adjacency.
- Insert adjacent SWAPs and immediately update both permutations.
- Do not restore the initial mapping at circuit end.
- Decompose each SWAP into exactly three physical CNOTs.
- Derive physical counts/depth from the routed, decomposed sequence.
- Preparation/body/total counts must not double-count.
- Level-1 noise receives exact physical counts once.

Use the single shared `route_sequence`; do not introduce a second routing policy.

**Sampling nuance:** Phase 5 engines reportedly apply logical operations in logical wire order and `sample_bitstrings` yields MSB-first logical variable bitstrings. Direct `decode_bits` is therefore consistent with that simulator path. Do not apply a second `pi_final` permutation to already-logical samples. Inspect actual code before changing this.

## 7. Completed phases and approval history

Phases 0–5 are reported completed and approved.

- **Phase 0:** Python 3.12 arm64 environment/runtime probes; `docs/ENV_REPORT.md`; `gate-0-green`.
- **Phase 1:** Core types, configuration, constants, seeding, manifests, `ObservableState`; `gate-1-green`.
- **Phase 2:** Simulator, noise, traces, splits, schedulers; fixes to reference-circuit depth, fidelity equation, expiry semantics, external workload backlog; `gate-2-green` and `gate-2-approved`.
- **Phase 3:** Allocation, QUBO, Ising; review fixes for decode casting, NaN budget, lower triangle, strict validation and reproducibility; `gate-3-green`.
- **Phase 4:** CP-SAT, heuristics, fallback, statistics, Pareto, S1/M1; deterministic smoke outputs; `gate-4-green`.
- **Phase 5:** Quantum simulation, Policy A routing, VQE/QAOA, fallback, Track A; `gate-5-green`, human approval at `465a4dc`.

### Phase 4 carry-forward findings — remain tracked
- **R-1:** `trace_set_hash` omitted when aggregate stage runs in isolation from Track B.
- **R-2:** Infinite `cohens_dz` can fail strict JSON serialization. Phase 10 must guard `math.isinf`/non-finite values before strict JSON serialization.
- **R-3:** Repeated YAML parsing per tick was deferred.

Do not claim these are resolved unless repository evidence proves it.

### Phase 5 reported verification
- `make gate-0`: 7 passed.
- `make gate-1`: 6 passed.
- `make gate-2`: 20 passed.
- `make gate-3`: 15 passed.
- `make gate-4`: 11 passed.
- `make gate-5`: 9 passed.
- Review suite: 6 passed.
- `make test`: 74 passed.
- Two Track-A smoke runs had identical `summary.json` and `config_snapshot.yaml` hashes.
- Level-1 vs Level-2 50-case validation: mean TV 0.0489, max TV 0.1131, mean absolute feasibility-probability difference for n=4 was 0.0020.
- n=14 FastSim calibration: 2.065 ms/evaluation and peak RSS 491.55 MiB.

These are historical reported results, not independently reproduced by Claude. Phase 5 audit Round 1 found H-1/L-1–L-4; Round 2 verified fixes with zero open findings. Records: `PHASE5_INDEPENDENT_REVIEW.md` and `PHASE5_HUMAN_SIGNOFF.md`.

## 8. Planned RL architecture

The overall hierarchy is PPO high-level resource orchestration, allocation/QUBO/Ising, DDQN adaptive ansatz, VQE, and classical fallback. Phase 6 concerns DDQN adaptive ansatz. Phase 7 concerns PPO/surrogate orchestration. Do not start Phase 7.

Potential DDQN circuit actions in the design include adding RX/RY/RZ blocks, adding entanglers, selecting an allowed entangler pattern, increasing depth, stopping construction, and possibly selecting an initialization template. Exact state/action/reward/circuit grammar must come from the current R3 draft and V2, not be invented.

## 9. Latest R3 Draft 3 independent audit — REVISE

The independent read-only audit dated 2026-12-16 returned **REVISE**. No Phase 6 implementation was authorized.

### Blocking B-1 — Oracle-derived training reward
R3 used `R_priv` with `oracle_gap` for step and terminal rewards. Labelling this an offline ablation did not prevent oracle information from entering training.

Required: remove oracle-derived reward shaping and any oracle-influenced training/model-selection path. Oracle may be used only in isolated post-training evaluation if it cannot feed back into training, rewards, transitions, checkpoint selection, hyperparameter selection or controller decisions.

### Blocking B-2 — Exact-statevector inner optimization influences transitions
Inner COBYLA selected `theta_{k+1}` using best ideal-mode energy; those parameters influenced subsequent shot-based observations/rewards. This is an indirect exact-statevector channel into DDQN experience.

Required: all inner optimization evaluations that can influence training transitions must use shot-based objective estimates. Exact-statevector diagnostics must be isolated so they cannot influence parameters, observations, rewards, checkpoint/hyperparameter selection or controller decisions.

### High H-1 — Initial observation sentinels
Initial energy, best-energy, feasibility and entropy sentinels were presented as estimates.

Required: neutral encodings plus explicit feature-availability masks; distinguish unavailable from genuine zero; define initial reward-delta semantics and dimensions.

### High H-2 — Observation-space contract
R3 proposed an unbounded Box, conflicting with V2 §14.9 `Box(-1.0, 1.0, (48,), float32)`.

Required: first investigate bounded transforms/normalization into [-1,1]. If unsuitable, propose a formal contract revision with justification, compatibility impact, ADR, contract-change record, tests and explicit human approval. Do not silently approve a change.

### High H-3 — Validation/checkpoint/curriculum mismatch
R3 used validation `norm_gap` for curriculum advancement and `q_hat` for checkpoint selection. V2 §15.4 specifies checkpoint selection by best validation `q_hat`-adjusted return.

Required: separate curriculum advancement from checkpoint selection; preserve V2 checkpoint criterion unless explicitly changed through governance; define deterministic tie-breaking and validation seeds. Never use locked test data for selection.

### Medium M-1 — Runtime projections
A calibration estimate was 170 evaluations/episode at n=12, deriving ~0.1499 s/episode and 7.49 min/3,000 episodes. A separate 2.5–8 minute projection assumed <85 evaluations/episode without measured curriculum distribution. Neural update/end-to-end estimates were projections.

Required: label unmeasured values as projections and state episodes, evaluations/episode, qubits, shots, optimizer budget, runs and worker assumptions. Measure end-to-end during authorized Gate 6 work.

### Medium M-2 — Termination semantics
Training terminal flags were not sufficiently distinguished from deployment safety exits, wall-clock timeout, exceptions or fallback.

Required: define normal termination, truncation, budget exhaustion, wall-clock safety timeout, deployment exception, classical fallback and invalid action/circuit; specify terminated/truncated, bootstrap mask, reward, replay insertion and operational logging.

### Audit-reported verified items
- Action table: `4 + 3×14 + 2×91 = 228 <= A_MAX=256` under max 91 allowed edges.
- Complete graph action counts for n=6,9,12: 52,103,172.
- Replay fields: 912 bytes/transition; 50,000 entries ~43.49 MiB.
- Episode profiles 100/3,000/8,000 match V2 §16.1.
- Phase 5 controller hook and `run_vqe` warm-start shape appeared compatible.
- Policy A resource counting and logical sampling path appeared consistent; do not add second final permutation to logical samples.
- Training n<=12 and hard cap 14 consistent with plan.
- Ensure `unlock_test=True` cannot be reached from training.

These are audit-reported findings, not a substitute for inspecting the current R3 document and code.

## 10. Immediate authorized task: R3 Draft 4 correction ONLY

Correct `docs/reviews/R3_ddqn_adaptive_ansatz.md` in response to all seven findings, then request a fresh independent read-only audit.

1. Remove `R_priv` and all oracle-derived training reward terms and oracle-influenced training/model-selection pathways.
2. Use shot-based inner VQE objective estimates for every evaluation that can influence DDQN training transitions.
3. Isolate exact-statevector diagnostics so they cannot feed learning or model selection.
4. Replace initial sentinel-as-estimate values with neutral encodings and explicit availability masks; define reward-delta initialization.
5. Reconcile observation space with V2 §14.9: investigate bounded transforms into [-1,1] first. If a change is necessary, propose but do not approve it; identify ADR/contract governance.
6. Separate curriculum advancement from checkpoint selection; checkpoint selection follows V2 §15.4 validation q-hat-adjusted return, with deterministic tie-breaking.
7. Label runtime estimates as projections and show workload/evaluation assumptions.
8. Define training termination vs deployment safety exits, timeouts, exceptions, fallback, replay and bootstrap semantics.
9. Cross-check edits against AGENTS.md, V2, Phase 5 contracts, ADRs, contract/deviation logs and carry-forward risks.
10. Preserve earlier audit history and the old REVISE decision.
11. Keep `Decision: PENDING`.

After Draft 4, stop and request a fresh independent read-only audit. Do not self-approve.

## 11. Mandatory agent governance

- Every phase begins with design review.
- Independent read-only audit must inspect the design and actual code.
- Resolve and independently re-verify findings.
- Keep design `Decision: PENDING` until explicit user approval.
- Implement only after explicit user approval.
- After implementation: run gates/tests, independent implementation audit, then human sign-off.
- Never approve on the user's behalf.
- Inspect Git status before work; preserve untracked user files.
- Never move/delete/overwrite historical tags.
- Do not commit/tag unless explicitly authorized.
- Do not weaken Phase 0–5 tests/invariants.
- Do not modify Phase 5 production code during this design-only task.
- Do not populate zero-byte stubs or add dependencies.
- No oracle/test-set leakage into training.
- Separate train, validation, locked test and OOD evaluation.
- Report measured results separately from estimates.
- No quantum-advantage claims.

## 12. Phase roadmap

- Phase 0: environment verification/calibration — approved.
- Phase 1: core scaffolding — approved.
- Phase 2: simulator, noise, traces, splits, baselines — approved.
- Phase 3: allocation, QUBO, Ising — approved.
- Phase 4: classical solvers, fallback, metrics, S1/M1 — approved.
- Phase 5: quantum simulation, circuits, routing, VQE/QAOA, fallback, Track A — approved.
- Phase 6: DDQN adaptive ansatz — design currently REVISE/PENDING; implementation unauthorized.
- Phase 7: PPO/surrogate orchestration — unauthorized.
- Phases 8–12: later integration/evaluation/extensions/release per V2; unauthorized until their gates.

Previously discussed optional extensions include noise-informed warm starts, GATv2 and Pareto/Nash-bargaining layers. They remain optional and phase-gated.

## 13. First-session instructions for Claude Code in VS Code

Before acting:
1. Confirm workspace root.
2. Read `AGENTS.md` fully.
3. Read relevant V2 sections, particularly Phase 6, §14.9 observation contract, §15.4 checkpoint protocol and §16.1 episode profiles.
4. Read the complete current `docs/reviews/R3_ddqn_adaptive_ansatz.md`.
5. Inspect any `R3_INDEPENDENT_REVIEW.md`; if absent, do not fabricate it.
6. Inspect Phase 5 source interfaces and contracts.
7. Inspect Git status, HEAD, origin, tags and the untracked R3 document.
8. Preserve the untracked R3 draft and inspect its diff before editing.
9. Work only on Draft 4 design correction.
10. After correction, request a fresh independent read-only audit. Do not implement DDQN.

### Paste-ready first prompt for Claude Code

You are joining an existing M.Tech research repository, Q-RAPID / RAQO. Read this entire `PROJECT_CONTEXT.md` and the repository's `AGENTS.md` before acting. `Q_RAPID_IMPLEMENTATION_PLAN_V2.md`, approved ADRs, signed-off reviews and actual production code are the governing sources.

First perform read-only repository inspection. Report workspace path, branch/HEAD/upstream, working tree, tags, current R3 document status, and confirm Phase 0–5 code remains untouched. Then inspect the complete R3 Draft 3 document and relevant V2/Phase 5 interfaces.

The latest independent R3 audit returned REVISE with B-1, B-2, H-1, H-2, H-3, M-1 and M-2. Correct the R3 design document to Draft 4 only, following Section 10 of this handoff. Do not implement DDQN, populate stubs, modify Phase 5, add dependencies, modify tests, commit or tag. Keep `Decision: PENDING`. Preserve old audit history and request a fresh independent read-only audit when Draft 4 is ready. Stop after reporting the corrections.

If repository contents contradict this handoff, stop and report the discrepancy rather than guessing.

---

**End of handoff.**
