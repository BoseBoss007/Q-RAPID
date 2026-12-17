# R3 Design Review — Phase 6: DDQN Adaptive Quantum Ansatz Controller

- **Project:** Q-RAPID / RAQO
- **Phase:** 6 (DDQN Adaptive Quantum Circuit Controller, Ansatz Design Environment, Features, Rewards, and Training Pipeline)
- **Authoritative Spec:** `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` (§3.2, §5.8, §6.1, §6.3, §14.7, §14.9, §15.4, §16.2, §16.6, §17.1, §19.1–19.2, §20 Gate 6)
- **Verified Repository Baseline:**
  - Branch `main` (`HEAD == origin/main`): `465a4dc` (`docs: record human Gate 5 approval for 822a1c7`)
  - Approved Phase 5 implementation (`gate-5-green`): `822a1c7cecf2314775dd9d80758939c15c508f74` (`0bf45e9c43a8aef4956e9862a34a5bc09ea5e6c3`)
  - Preserved immutable tags: `gate-0-green`, `gate-1-green`, `gate-2-green`, `gate-2-approved`, `gate-3-green`, `gate-4-green`, `gate-5-green`
  - Phase 6–12 stubs verified at `0` bytes: `src/qrapid/envs/circuit_env.py`, `src/qrapid/agents/{__init__,circuit_controller,ddqn,features,ppo_train,rewards}.py`, `experiments/train_ddqn.py` (`src/qrapid/agents/observable.py` is Phase 1)
- **Revision:** Draft 9 (documentation correction resolving interface and V2 48-dimensional encoding ambiguities; not approved)
- **Date:** 2026-12-16
- **Reviewer:** Pending human approval
- **Decision:** PENDING

---

## Revision History

| Draft | Trigger | Summary of Changes |
|---|---|---|
| Draft 1 | Phase 6 R3 initiation | Initial complete mathematical, algorithmic, interface, resource, and Gate 6 design review (`Decision: PENDING`). |
| **Draft 2** | Independent Audit (`2c204729`, `REVISE`) | Resolved **H-1** (deterministic modelled `wall_used_s` for state slot 40; real clock strictly out-of-band safety guard; explicit Reproducibility section), **H-2** (slots 8–9 `qp.penalties["A"|"B"]` dict lookup; slot 11 `qp.instance.demand` / `capacity`), **H-3** (explicit `evals_used >= construction_cap` termination and unified `terminated=True, truncated=False, done=True` semantics), **H-4** (`AnsatzDesignEnv.observation_space = Box(-np.inf, np.inf, (48,), float32)` promoted to `R3-D7` / planned `CC-008`, plus slot 25 intersection guard), **H-5** (added `masks: bool[50000, 256]` to `Transitions` & replay buffer (`43.49 MiB`) for legal-action dueling consistency), **H-6** (unified `ddqn_reward` signature and resolved `q̂_priv = -1.0` infeasible baseline as `R3-D8`), **M-1** (corrected §16.1 DDQN episodes to `3,000` `standard` / `8,000` `full`), **M-2** (replaced `greedy_solve` with `greedy(inst, order="fcfs")`), **M-3** (aligned `build_action_table` `<= 256` padding, added `.device` & `theta_warm` rules on `CircuitController`, specified `AnsatzDesignEnv` `instances` & `build_fast_engine_for_device`), **M-4** (removed all draft prose), and **L-1** (clarified slots 2, 3/47 threshold, 6 `triu_indices`, 38, and `ddqn_state` 6-arg defaults). |
| **Draft 4** | Independent audit (`docs/reviews/R3_INDEPENDENT_REVIEW.md`, `REVISE`) | Design-only corrections for **B-1/B-2** (remove oracle-derived training reward and prohibit exact-statevector-driven inner optimization), **H-1** (explicit availability for pre-measurement features), **H-2** (bound feature transforms and proposed 55-value observation contract with approval dependency), **H-3** (separate validation-only curriculum advancement and checkpoint selection without oracle metrics), **M-1** (itemized projections, all labeled unmeasured), and **M-2** (separate training termination/truncation from deployment exits). Drafts 1–3 and their audit history are retained as historical records; the prior REVISE recommendation is unchanged. |
| **Draft 5** | Fresh independent audit of Draft 4 (`REVISE`) | Resolve the 48-versus-55 contract recommendation, restore exact V2 reward-signature consistency while keeping Phase 6 training oracle-free, specify formal governance for removing V2 privileged-reward alternatives, and consolidate complete training/deployment termination semantics. Drafts 1–4 and all prior audit history are retained; `Decision: PENDING` remains unchanged. |
| **Draft 6** | Mathematical correction following review of Draft 5 | Replace the incorrect proposed bounded transform with `T(x)=x/(1+|x|)`; define strict monotonicity, finite-input rejection, inverse, and zero/unavailable availability semantics. Preserve Drafts 1–5, all audit history, the operative V2 48-dimensional contract, and `Decision: PENDING`. |
| **Draft 7** | Documentation correction following review of Draft 6 | Reject modified 48-dimensional Option A as an implementation path, identify unmodified V2 48 as the sole fallback, and make continuous, Boolean, one-hot, and unknown-category encodings explicit. Preserve Drafts 1–6, all audit history, governance gates, and `Decision: PENDING`. |
| **Draft 8** | Documentation correction following review of Draft 7 | State explicitly that the unmodified V2 48-dimensional compatibility baseline lacks the seven explicit availability indicators; retain Option A as rejected, Option B as the proposed 55-dimensional contract, and block implementation pending formal human resolution of that limitation. Refine Gate 6 categorical tests without changing prior contracts or governance. |
| **Draft 9** | Fresh independent audit of Draft 8 (`REVISE`) | Restore the exact V2 `hamiltonian_features` signature; identify any `init_chosen` parameter as an unapproved proposed contract change; state that the approved bounded encoding for the operative V2 48-dimensional path is not established unambiguously; and make replay availability fields conditional on proposed Option B. Preserve Drafts 1–8, the original audit history, `Decision: PENDING`, and implementation STOPPED. |

---

## 1. Scope, Non-Goals, and Governance Alignment

### In-Scope (Phase 6 Only)
1. **DDQN Discrete Circuit Action Table & Masking:** Canonical 256-slot `CircuitAction`, `build_action_table`, and `action_mask` over hardware-restricted interaction graphs (`§14.7`, with completeness guard `R3-D1`).
2. **Oracle-Free State & Feature Extraction (`src/qrapid/agents/features.py`):** Draft 9 recommends retaining the 55-value representation only as a proposed formal contract change: bounded versions of the 48 V2-ordered features plus seven measured-feature availability indicators. Until R3-D7 governance is completed and human `PROCEED` is granted, the only compatibility baseline is V2 §14.9: `STATE_DIM_DDQN = 48`, `Box(-1, 1, (48,), float32)`. That unmodified baseline does **not** provide the seven explicit availability indicators and therefore must not be described as equivalent to Option B's availability semantics. The proposed 55-value design is not an implementation contract, and its bounded encoding must not be silently applied to the unresolved V2 baseline.
3. **Shaped & Telescoping Reward Functions (`src/qrapid/agents/rewards.py`):** `ddqn_reward` retains the exact V2-compatible signature, including the optional `oracle_gap: float | None = None` parameter, while Phase 6 uses only the deployable, shot-based difference-form `R_obs` (`§6.3`, `§14.9`). Every Phase 6 training call must use `kind="obs", oracle_gap=None`; no Phase 6 training environment, controller, or caller exposes a reward-mode selector or accepts oracle data. Any non-`None` `oracle_gap` on a Phase 6 path is rejected. Oracle values and oracle-derived gaps are excluded from all Phase 6 training inputs, rewards, transitions, replay, selection decisions, curriculum decisions, and controller decisions.
4. **Adaptive Design Environment (`src/qrapid/envs/circuit_env.py`):** `AnsatzDesignEnv(gymnasium.Env)` implementing step-wise circuit synthesis, short inner COBYLA refinement (`ev_step = 6` with zero-initialised identity extension), finite-shot observation evaluation via `build_fast_engine_for_device`, strict `construction_cap` budget enforcement (`floor(0.5 * max_evals)`), Policy A `route_sequence` physical resource accounting (`circuit_counts`), and deterministic seeding.
5. **Double-DQN Learner & Replay (`src/qrapid/agents/ddqn.py`):** V2-compatible implementation is `48 → 128 → 128 → 256`; the alternative `55 → 128 → 128 → 256` MLP is proposed only under R3-D7 and cannot be implemented before governance approval. Both proposals retain the masked Double-DQN rules, Huber loss, Adam `lr = 1e-3`, `γ = 0.98`, replay buffer `50,000`, batch `64`, hard target sync every `500` gradient steps, gradient clip `10.0`, legal-action ε-greedy linear decay `1.0 → 0.05` over `40%` of episodes, and resumable checkpoints including RNG states.
6. **Unified Controller Interface (`src/qrapid/agents/circuit_controller.py`):** `CircuitController` exposing `.device` and supporting modes `"ddqn"`, `"fixed_hea"`, `"fixed_hea_onehot"`, and `"random"` (plus `NotImplementedError` placeholder for Phase 11 `"e1_warm"`), matching Phase 5's `solve_round` `controller.design(qp, budget, opt_dev, design_rng) -> (AnsatzSpec, construction_evals, theta_warm)` hook (`src/qrapid/solvers/fallback.py:242-254`).
7. **Curriculum Training Script (`experiments/train_ddqn.py`):** Reproducible Track-A training (`stage 1: n ∈ {6, 8}`, `stage 2: n ≤ 10`, `stage 3: n ≤ 12` ≤ `QUBIT_CAP_TRAIN`), device/noise domain randomisation (`configs/optimizer_devices.yaml`), validation checkpoint selection, and Gate 6 test suite (`tests/test_phase6_ddqn.py`).

### Strict Non-Goals (Deferred to Phases 7–12)
- No Surrogate model (`src/qrapid/surrogate/*`) or PPO orchestration (`agents/ppo_train.py`, `envs/qaas_env.py`) — Phase 7.
- No closed-loop `RAQOOrchestrator` / S3–S7 integration (`raqo/orchestrator.py`) — Phase 8.
- No API, Streamlit dashboard, MLflow tracking, or full benchmark aggregation (`api/*`, `tracking/*`, `metrics/aggregate.py`) — Phases 9–10.
- No Extensions E1–E3 (`CRY` warm-start gate execution, GATv2 graph controller, Pareto/Nash selection; `extensions/*`) — Phase 11 (`≥ M2`).
- No edits to Phase 0–5 behaviour, `tests/test_phase4_classical_solvers.py` and `tests/test_phase5_quantum_engines_vqe.py` AST import-isolation rules, or dependency pins in `requirements*.txt`.

### Carry-Forward Safeguards Preserved
- **Phase 4 (`R-1`, `R-2`, `R-3`):** No alteration to `R-1` standalone trace hash discipline, `R-2` (`cohens_dz` ±∞ JSON guard planned for Phase 10), or `R-3` YAML parse structure.
- **Phase 5 (`D1`–`D5`, Policy A `ADR-0004`):** Continuous dynamic logical-to-physical routing via `route_sequence`, non-overlapping `init + body == total` counts via `circuit_counts` / `apply_level1_noise`, `QUBIT_CAP_HARD = 14`, `QUBIT_CAP_TRAIN = 12`, `MEM_CEILING_MB = 512`, and unpermuted bitstring decoding via `pi_final`.

---

## 2. Section A: Problem Formulation and Boundary with VQE

### Why Adaptive Ansatz Construction (DDQN) over Fixed HEA / Naive Heuristics
Under noisy intermediate-scale QaaS simulation (`p2q ∈ [0, 0.05]`, heterogeneous topologies `all_to_all`, `line`, `ring`, `grid`, and unseen `heavy_hex_like`), fixed hardware-efficient ansatzes (`fixed_hea`, `fixed_hea_onehot` at depth `L ∈ {2, 3}`) suffer a structural mismatch:
1. **Parameter and evaluation starvation under tight budgets:** At budget level `0` (`max_evals = 60`), a 2-layer HEA on `n = 12` qubits has `24` variational parameters and `2 · |E_dev|` entanglers, leaving `< 3` simplex steps per coordinate for derivative-free `COBYLA` while injecting depolarising noise from redundant two-qubit gates on inactive couplings.
2. **Graph and slack asymmetry:** QUBO instances generated by `AllocationInstance` combine one-hot blocks, capacity chains/slack qubits, and near-zero couplings `J_kl`. A fixed topology-blind layer places entanglers over all `device_edges` rather than prioritising active edges `E_allowed = {(k, l) : |J_kl| > 1e-12} ∩ E_dev(topology, n)` and selecting between `hadamard`, `zero`, and `onehot_w` initial states conditioned on capacity tightness and noise level.
3. **Why Double-DQN rather than continuous-discrete RL or genetic search:** Action selection is strictly finite and discrete (`|A| ≤ 256` padded), episode horizons are short (`≤ K_MAX_GATES + 1 = 25` steps), and hardware-connectivity and gate-duplication rules induce state-dependent invalid-action masks. Replay uses the operative V2 `48`-value observation; the 55-value representation with seven measurement-availability indicators is only the proposed Option B in §B.2 and cannot be used before approval. Runtime is projected from Phase 0 circuit calibration only and is not an established end-to-end training result (§8).

### Exact Controller–VQE Boundary
1. **Layer C (DDQN `CircuitController.design`):** Outputs `(spec: AnsatzSpec, construction_evals: int, theta_warm: np.ndarray)` using at most `construction_cap = budget.max_evals // 2` circuit/probability evaluations (keeping all state estimates shot-based at `SHOTS_STATE = 256`).
2. **Layer B (Phase 5 `run_vqe` in `solve_round`):** Receives `spec`, `theta0 = theta_warm`, and remaining evaluation budget `rem_evals = max(1, budget.max_evals - construction_evals)`. Because `construction_evals ≤ budget.max_evals // 2` and `budget.max_evals ≥ 60`, `rem_evals ≥ ceil(0.5 * budget.max_evals) ≥ 30` holds in standard budgets. `run_vqe` optimises continuous parameters `theta` via `COBYLA(rhobeg=0.5)` and draws `budget.shots_final` samples for `rank_candidates` / `best_feasible`.
3. **Matched-Budget Fairness (`§16.2`, `§17.2`):** Total `n_circuit_evals = construction_evals + vqe_res.n_evals ≤ budget.max_evals` is charged identically to fixed HEA / QAOA comparators. Every forward probability pass for inner `COBYLA` refinement and every state-observation `shots_state` sampling pass increments `evals_used` (`V2 §6.3` charges each sampling pass as `+1` evaluation so reused probability vectors are never undercharged).

---

## 3. Section B: Mathematical Formulation

### B.1 Markov Decision Process Definition
For a problem–device pair `(qp: QuboProblem, device: OptimizerDeviceSpec, budget: BudgetLevel, greedy_obj: float)` sampled from Track-A training (`n ≤ QUBIT_CAP_TRAIN = 12`; hard limit `n ≤ QUBIT_CAP_HARD = 14`, `budget.max_gates >= 1`, `budget.max_evals >= 2`):
- **State space:** The V2 compatibility baseline remains `S ⊂ [-1,1]^48` (`float32`), without the seven explicit availability indicators. The 55-value state in §B.2 is a proposed alternative only and is not available to implementation until R3-D7 approval. The human reviewer must formally decide whether the availability limitation is acceptable under the unmodified V2 baseline or whether Option B should proceed through formal approval; until that decision, Phase 6 implementation remains blocked.
- **Action space `A = {0, …, 255}` (`Discrete(256)`):** Padded canonical `CircuitAction` table (`§4.1`) with binary validity mask `m(s_k) ∈ {True, False}^256` (`action_mask`).
- **Budget constants:** `eff_max_gates = min(budget.max_gates, K_MAX_GATES)` (where `K_MAX_GATES = 24`); `construction_cap = max(1, budget.max_evals // 2)`.
- **Initial state (`k = 0`):**
  - `init_chosen = False`, `spec_0 = AnsatzSpec(n_qubits=qp.n, init="zero", ops=())`, `theta_0 = np.zeros(0, dtype=np.float64)`.
  - Before the first circuit measurement, energy, feasibility, entropy, and best sampled feasible-objective measurements are **unavailable**, not measured zeros or sentinel estimates. Their normalized feature values use neutral `0.0` in `[-1,1]`; a separate seven-element Boolean availability vector (energy estimate, running-best energy, energy delta, feasibility probability, best feasibility probability, entropy, best feasible objective) is all `False`. In the proposed flat observation it is encoded as `-1.0` per unavailable indicator. `shots_used = 0` is a known counter, not a measurement. The numeric neutral values do not enter rewards while their availability bits are false. History potentials start at zero/unavailable; first measurement initializes the observed potentials and yields the change from the explicit neutral potential, as defined in §5.2.
  - `BudgetUse_0 = BudgetUse(evals_used=0, max_evals=budget.max_evals, wall_used_s=0.0, limit_s=budget.time_limit_s)`.
  - **Only** `SET_INIT_ZERO` (idx 1), `SET_INIT_H` (idx 2), and `SET_INIT_ONEHOT` (idx 3) are legal at `k = 0`.
- **Transition dynamics `(s_k, a_k) -> (s_{k+1}, r_k, terminated, truncated, info)`:**
  1. Validate `0 <= int(a_k) < A_MAX` and `bool(mask_k[a_k])`; illegal actions raise `ContractError`.
  2. Set `engine = build_fast_engine_for_device(qp.n, device, qp=qp)` (once per episode, deterministic).
  3. **If `a_k` is `SET_INIT_*`:** set `spec_{k+1} = AnsatzSpec(qp.n, init_map[a_k], ())`, `init_chosen = True`, `theta_{k+1} = np.zeros(0, dtype=np.float64)`. Physical preparation costs (`init_n_2q`, `init_depth`) are accounted immediately via Policy A `circuit_counts(spec_{k+1}, qp, device=device)`. Perform `1` probability evaluation and draw `shots_state` samples (`evals_used += 1`, `shots_used += shots_state`).
  4. **If `a_k` is `STOP`:** no gate is appended and no new circuit evaluation is run (`deltas = ResourceDelta(0, 0, 0)`, `shot_stats_{k+1} = shot_stats_k`); episode terminates (`terminated = True, truncated = False`).
  5. **If `a_k` is `ADD_*`:** append `GateOp(kind, wires, param_idx)` to `spec_k.ops` to form `spec_{k+1}` and compute `counts_{k+1} = circuit_counts(spec_{k+1}, qp, device=device)`.
     - Compute remaining construction budget `rem_cap = construction_cap - evals_used` (strictly `>= 1` prior to step execution because episodes terminate as soon as `evals_used >= construction_cap`). Reserve `1` evaluation for the mandatory state-observation sampling pass.
     - If `a_k` is parametrised (`ADD_RX`, `ADD_RY`, `ADD_RZ`): extend `theta_ext = np.concatenate([theta_k, [0.0]])` (`R(0) = I`). Let `m_inner = min(cfg.ev_step, max(0, rem_cap - 1))`. If `m_inner >= 1`, run inner COBYLA from `theta_ext`; every objective call draws `shots_opt` samples from the device-aware engine and evaluates the sampled mean QUBO energy. Keep the parameter vector with the best **shot-estimated** objective (ties use earliest evaluation index). Count every objective evaluation against `m_inner`; use a dedicated seeded generator stream. No analytic expectation, exact statevector probability, exact statevector energy, or oracle quantity may select `theta_{k+1}`. If `m_inner == 0`, keep `theta_{k+1} = theta_ext`, `evals_inner = 0`.
     - If `a_k` is unparametrised (`ADD_CNOT`, `ADD_CZ`): `theta_{k+1} = theta_k`, `evals_inner = 0`.
     - Execute `1` probability + `shots_state` sampling pass at `theta_{k+1}` (`evals_used += evals_inner + 1`, `shots_used += shots_state`).
  6. **Unified Episode Termination (`R3-D4` / `H-3`):**
     The episode terminates with **`terminated = True, truncated = False`** (so `(1 - terminated) = 0.0` in the Double-DQN target `y_i`) and receives terminal reward `r_T^term` in `ddqn_reward(..., terminal=True)` iff **any** of the three MDP stopping conditions holds after applying step `k`:
     - **(i)** `a_k == 0` (`STOP`), OR
     - **(ii)** `len(spec_{k+1}.ops) >= eff_max_gates` (`max_gates` reached), OR
     - **(iii)** `evals_used >= construction_cap` (`construction_cap` reached).
     - Note on corner case **(iii)**: If `evals_used >= construction_cap` occurs while `spec_{k+1}.n_params() == 0` (possible only for tiny synthetic `max_evals = 2`, `construction_cap = 1`), the episode terminates cleanly with `theta_warm = np.zeros(0, dtype=np.float64)` (`vqe.py:179` supports 0-parameter circuits cleanly by evaluating `initial_state` directly).
- **Determinism of `BudgetUse.wall_used_s` (`H-1`):**
  To guarantee exact state determinism across identical seeds and hardware speeds, `BudgetUse.wall_used_s` uses the deterministic modelled time `evals_used * per_eval_model_s` (default source `Config.opt_device_timing`: `1024 * 0.0005 + 0.3 = 0.812 s/eval`, or an injected deterministic constant). Live `time.perf_counter()` never enters an agent observation or reward. A deployment-only wall-clock safety limit is handled by the operational exit contract in §7.
- **Discount factor:** `γ = 0.98` (`configs/agents/ddqn.yaml`). Effective horizon `≤ 25` steps, so `γ^25 ≈ 0.603`.

### B.2 Bounded DDQN Features and Measurement Availability (proposed alternative `STATE_DIM_DDQN = 55`, `float32`)
Draft 9 distinguishes three statuses. **Option A** is the proposed modified 48-dimensional availability encoding that would alter existing feature meanings or discard information; it cannot preserve all 48 meanings and also provide seven collision-free availability indicators because a genuine zero and an unavailable value would collide unless a feature domain is changed or information is discarded. Option A is rejected and is not an implementation path or fallback. **Option B**, recommended but not approved, is the proposed 55-dimensional observation contract. It preserves every V2 raw feature definition and adds explicit availability without collisions. The first 48 positions retain the V2 feature order; positions `48–54` are the seven indicators. The **unmodified V2 48-dimensional contract** is the compatibility baseline if Option B is rejected or not approved, but it has no seven explicit availability indicators and must not be presented as providing equivalent availability semantics. The human reviewer must formally resolve both the availability limitation and the unresolved approved bounded encoding for the V2 baseline; until that resolution, Phase 6 implementation remains blocked.

For every finite continuous raw feature value `x`, use the symmetric bounded encoding
\[
T(x)=\frac{x}{1+|x|}.
\]
The implementation MUST reject non-finite input (`NaN`, `+∞`, or `−∞`) before evaluating `T`; it MUST raise a typed contract/validation error rather than emit a feature. For `x<0`, `T(x)=x/(1-x)` and `T'(x)=1/(1-x)^2>0`; for `x≥0`, `T(x)=x/(1+x)` and `T'(x)=1/(1+x)^2>0`. The two branches agree at `x=0`, where `T(0)=0`, so `T` is strictly increasing over all real inputs. Also, `|T(x)|=|x|/(1+|x|)<1` for every finite real `x`, hence `-1<T(x)<1`. On `y∈(-1,1)`, the inverse is
\[
T^{-1}(y)=\frac{y}{1-|y|},
\]
which is useful only for finite encoded values strictly inside the open interval; Boolean/one-hot endpoints are not inverse-transformed as continuous measurements.

The table below preserves the underlying raw feature formulas. The continuous slots are `0–12`, `14–20`, `25–40`, `45–47`, and measurement slots `31–37` when available; for these rows, the final state value is `T(raw_value)` after the stated raw formula is evaluated and finite-checked, including negative-valued raw features such as energy deltas and clipped greedy-relative objective changes. Slot `13` (`allow_defer`) and slot `24` (`init_chosen`) are Boolean features: their raw `0.0/1.0` definitions are preserved, then encoded as `-1.0/+1.0` for false/true. Slots `21–23` are the initialization one-hot: after initialization, each raw bit `0/1` is encoded as `-1.0/+1.0`; before initialization, the explicit neutral vector `[0,0,0]` is retained as `[0,0,0]`. Slots `41–44` are the topology one-hot: an in-distribution raw bit `0/1` is encoded as `-1.0/+1.0`, while held-out OOD `heavy_hex_like` uses the explicit unknown-category vector `[0,0,0,0]`. Thus every categorical output remains in `[-1,1]`, and the neutral unknown/uninitialized vectors are not confused with valid one-hot categories by the documented state conditions. For the seven availability-bearing measurement slots, an available genuine zero is encoded as feature value `0` with availability `+1`; an unavailable measurement is encoded as neutral feature value `0` with availability `-1`; an available nonzero measurement is encoded as `T(x)` with availability `+1`. The appended indicator therefore distinguishes the first two cases even though their numeric feature values are both zero. Until the required governance is approved, this entire Option B section is a proposal only and V2's 48-dimensional contract remains operative. Let `K = K_MAX_GATES = 24`, `N = len(qp.job_groups)`, `n = qp.n`, `c_max = max(float(qp.c_max), 1e-12)`, `ising = qubo_to_ising(qp)`, `s = max(float(np.max(np.abs(ising.h))) if n > 0 else 0.0, float(np.max(np.abs(ising.J))) if n >= 2 else 0.0, 1e-12)`. Other raw feature formulas remain those listed below; only their final bounded encoding is specified here.

| Slots | Dim | Block | Exact raw normalized definition (`float32`, finite-checked); final continuous encoding is `T(raw)` | Source & Oracle Hygiene |
|---:|---:|---|---|---|
| `0` | 1 | Hamiltonian | `n / 14.0` (`QUBIT_CAP_HARD`) | `qp.n` (obs) |
| `1` | 1 | Hamiltonian | `N / 4.0` | `len(qp.job_groups)` (obs) |
| `2` | 1 | Hamiltonian | `mean(len(g) for g in qp.job_groups) / 4.0` if `N > 0` else `0.0` (option + optional `DEFER` choices in QUBO group, bounded `<= 4 = MAX_OPTIONS_PER_JOB`) | `qp.job_groups` (obs) |
| `3` | 1 | Hamiltonian | `|{k<l : |J_kl| > 1e-12}| / max(n*(n-1)//2, 1)` | `ising.J` (obs) |
| `4` | 1 | Hamiltonian | `mean(|ising.h|) / s` if `n > 0` else `0.0` | `ising.h` (obs) |
| `5` | 1 | Hamiltonian | `std(|ising.h|) / s` if `n > 0` else `0.0` | `ising.h` (obs) |
| `6` | 1 | Hamiltonian | `mean(|J_upper|) / s` if `n >= 2` else `0.0` (`n*(n-1)//2` upper pairs) | `ising.J` (obs) |
| `7` | 1 | Hamiltonian | `max(|J_upper|) / s` if `n >= 2` else `0.0` | `ising.J` (obs) |
| `8` | 1 | Hamiltonian | `clip((float(qp.penalties["A"]) / c_max) / 20.0, 0.0, 1.0)` (`H-2` dict lookup) | `qp.penalties` (obs) |
| `9` | 1 | Hamiltonian | `clip((float(qp.penalties["B"]) / c_max) / 20.0, 0.0, 1.0)` (`H-2` dict lookup) | `qp.penalties` (obs) |
| `10` | 1 | Hamiltonian | `clip(std(qp.cost_vec) / max(float(mean(qp.cost_vec)), 1e-12), 0.0, 3.0) / 3.0` | `qp.cost_vec` (obs) |
| `11` | 1 | Hamiltonian | `clip(float(np.sum(qp.instance.demand)) / max(float(np.sum(qp.instance.capacity)), 1e-12), 0.0, 2.0) / 2.0` (`H-2`) | `qp.instance` (obs) |
| `12` | 1 | Hamiltonian | `n_slack_qubits(qp) / 8.0` (bits in `0..n-1` not in any `qp.job_groups`) | `qp.job_groups` (obs) |
| `13` | 1 | Hamiltonian Boolean | Raw: `1.0 if qp.instance.allow_defer else 0.0`; final: `-1.0` false, `+1.0` true | `qp.instance` (obs) |
| `14` | 1 | Hamiltonian | `clip((qp.e_ub - qp.e_lb) / (max(N, 1) * c_max), 0.0, 10.0) / 10.0` | Analytic `e_ub, e_lb` (obs) |
| `15` | 1 | Hamiltonian | `λ̂_design = ((1 - device.p1q)**counts["n_1q"]) * ((1 - device.p2q)**counts["n_2q"])` if `init_chosen` else `1.0` | Policy A `counts` + `device` (obs) |
| `16` | 1 | Circuit | `len(spec.ops) / K` | `spec.ops` (obs) |
| `17` | 1 | Circuit | `spec.n_params() / K` | `spec` (obs) |
| `18` | 1 | Circuit | `counts["depth"] / K` (Policy A physical depth; may exceed `1.0` under routing `H-4`) | `circuit_counts` (obs) |
| `19` | 1 | Circuit | `counts["n_2q"] / K` (Policy A physical 2Q gates incl. `init_n_2q + 3*routing_swaps`; may exceed `1.0`) | `circuit_counts` (obs) |
| `20` | 1 | Circuit | `max(eff_max_gates - len(spec.ops), 0) / K` (`steps_left / K`) | `max_gates`, `spec` (obs) |
| `21–23` | 3 | Circuit one-hot | Raw: `[1,0,0]`=`zero`, `[0,1,0]`=`hadamard`, `[0,0,1]`=`onehot_w`, or raw `[0,0,0]` if `not init_chosen`; final initialized bits map `0→-1.0`, `1→+1.0`, while the pre-initialization neutral vector remains `[0,0,0]` | `init_chosen`, `spec.init` (obs) |
| `24` | 1 | Circuit Boolean | Raw: `1.0 if init_chosen else 0.0`; final: `-1.0` false, `+1.0` true | env state (obs) |
| `25` | 1 | Circuit | `len(used_edges & E_allow_set) / max(len(E_allow_set), 1)` (edge usage fraction in `[0, 1]` `H-4`) | `spec.ops`, `E_allow` (obs) |
| `26–30` | 5 | Gate hist | `[cnt("RX"), cnt("RY"), cnt("RZ"), cnt("CNOT"), cnt("CZ")] / K` over `spec.ops` | `spec.ops` (obs) |
| `31` | 1 | ShotStats | `0.0` if unavailable; otherwise apply `T` to `shot_stats.e_norm_est` (including genuine zero, which remains `0.0`) | shot estimate; availability bit 48 |
| `32` | 1 | ShotStats | `0.0` if unavailable; otherwise apply `T` to running best shot estimate | shot estimate; availability bit 49 |
| `33` | 1 | ShotStats | `0.0` until two valid measurement states; otherwise apply `T` to observed best-energy change | shot estimate; availability bit 50 |
| `34` | 1 | ShotStats | `0.0` if unavailable; otherwise apply `T` to shot-estimated feasibility rate | shot estimate; availability bit 51 |
| `35` | 1 | ShotStats | `0.0` if unavailable; otherwise apply `T` to best observed feasibility rate | shot estimate; availability bit 52 |
| `36` | 1 | ShotStats | `0.0` if unavailable; otherwise apply `T` to empirical entropy per qubit | shot estimate; availability bit 53 |
| `37` | 1 | ShotStats | `0.0` until a feasible sample; otherwise apply `T` to clipped greedy-relative best sampled objective (including negative values) | sampled feasible candidate; availability bit 54 |
| `38` | 1 | ShotStats | `min(shot_stats.shots_used / max(budget_used.max_evals * shots_state, 1), 1.0)` (`shots_used_frac`, `L-1`) | `ShotStats`, `BudgetUse` (obs) |
| `39` | 1 | ShotStats | `budget_used.evals_used / max(budget_used.max_evals, 1)` | `BudgetUse` (obs) |
| `40` | 1 | ShotStats | `budget_used.wall_used_s / max(budget_used.limit_s, 1e-9)` (deterministic modelled time `H-1`) | `BudgetUse` (obs) |
| `41–44` | 4 | Device categorical one-hot | Raw: topology one-hot for in-distribution `[all_to_all, line, ring, grid]`; raw unknown-category `[0,0,0,0]` for held-out OOD `heavy_hex_like`; final in-distribution bits map `0→-1.0`, `1→+1.0`, while OOD remains `[0,0,0,0]` (`R3-D2`) | `device.topology` (obs) |
| `45` | 1 | Device | Raw `device.p2q * 100.0`, then apply `T` | `device.p2q` (obs) |
| `46` | 1 | Device | Raw `device.p1q * 1000.0`, then apply `T` | `device.p1q` (obs) |
| `47` | 1 | Device | `len(E_allow) / max(n * (n - 1) // 2, 1)` (`device ∩ interaction graph` density) | `device`, `ising.J` (obs) |
| `48–54` | 7 | Availability | For slots `31–37` respectively, `+1.0` if a measurement exists, `-1.0` otherwise; this metadata is not passed through `T` | State metadata; no oracle/hidden data |

**Dimension Check for proposed Option B:** `16 + 10 + 5 + 10 + 7 = 48` base features plus 7 availability indicators = 55. `hamiltonian_features` remains the 23 base fields `0–15,41–47`; the proposed `ddqn_state` returns 55 values. This is not the operative implementation contract and changes V2's `STATE_DIM_DDQN=48` and network input width. Option A is rejected and is not a fallback. The unmodified V2 48-value contract is only a compatibility baseline without explicit availability indicators; it is not availability-equivalent to Option B. The current approved repository materials do not establish unambiguously which approved bounded encoding keeps every operative V2 48-dimensional feature within `Box(-1,1,(48,),float32)`: the bounded table above belongs to proposed Option B and MUST NOT be silently applied to the V2 baseline, while the original V2 raw feature definitions alone do not establish that bound for every slot. This is an unresolved contract blocker requiring human governance resolution; no third encoding is introduced by this draft and implementation is not authorized.
**Information boundary:** no feature accesses oracle objective/gap, exact statevector amplitudes or expectations, surrogate predictions, or hidden simulator fields. Availability indicates only whether permitted shot-derived observations exist. Paired runs differing only in inaccessible oracle/test payloads must produce identical training instances, states, rewards, action decisions, gradients, checkpoints, curriculum decisions, and selection outcomes.

### B.3 Normalized Energies and Bounds
Let `e_diag = qp.energies()`, analytic QUBO bounds `e_lb = qp.e_lb`, `e_ub = qp.e_ub`. These are problem-derived observable constants, not statevector measurements. For a shot sample vector `S_k` of `M = shots_state` bitstrings drawn from `engine.probs(spec, theta, init_state)` (wrapped in `NoisyEngineWrapper` when `device.noise_level == 1`, noting `AnsatzDesignEnv` passes routed counts cleanly via `build_fast_engine_for_device`):
$$E_{\text{shot}, k} = \frac{1}{M}\sum_{m=1}^{M} e_{\text{diag}}[S_{k,m}], \qquad \hat{e}_k = \mathrm{clip}\!\left(\frac{E_{\text{shot}, k} - e_{\text{lb}}}{\max(e_{\text{ub}}-e_{\text{lb}},10^{-12})},0,1\right)$$
The training optimizer uses the same sampled-mean form for every objective evaluation (`shots_opt=SHOTS_STATE=256` unless a review-approved budget specifies otherwise). It may internally sample from a simulator distribution, but only the resulting sample mean and shot-derived statistics may affect parameter selection, transitions, rewards, or learning. Exact probability arrays, exact expectations, exact statevector diagnostics, and exact objective gaps are not returned to optimizer-selection logic or any agent path. Any exact-statevector diagnostic is post hoc and read-only against a frozen shot-only trajectory; it cannot mutate parameters, observations, rewards, replay, gradients, checkpoints, hyperparameters, curriculum state, or controller state. Running-best energy is unavailable until the first sample; define its reward potential as $U_e=0$ while unavailable and $U_e=1-\hat e_{best}$ once measured. This avoids treating a sentinel as an observation and makes the first observed potential transition explicit.
Empirical feasibility rate and Shannon entropy (base 2):
$$\hat{p}_{\text{feas}, k} = \frac{1}{M}\sum_{m=1}^{M} \mathbf{1}[\text{decode\_bits}(qp, S_{k,m}).\text{feasible}], \qquad \hat{H}_k = -\sum_{b \in \text{supp}(S_k)} \hat{p}(b)\log_2 \hat{p}(b) \in [0, n]$$
And best sampled feasible allocation objective improvement over deployable `greedy(qp.instance, order="fcfs")`:
$$\hat{q}_k = \begin{cases} \mathrm{clip}\!\left(\frac{\text{obj}_{\text{greedy}} - \text{obj}^*_{\text{feas}, \le k}}{\max(N, 1)\cdot c_{\max}},\; -1,\; 1\right) & \text{if } \exists \text{ feasible sample in steps } 1\dots k \\ 0 & \text{otherwise} \end{cases}$$
where `obj^*_feas,<=k` is the minimum planning objective `qp.objective_vector()[idx]` among feasible bitstrings observed in `S_1, ..., S_k`. Because `FastSimEngine.probs` and `NoisyEngineWrapper.probs` (`src/qrapid/quantum/engines.py`) execute `spec.ops` in **logical** wire order `0..n-1` (`solvers/fallback.py:291`), sampled bitstrings `S_k` are already in logical qubit order and MUST be passed directly to `decode_bits` without calling `unpermute_samples(..., pi_final)` (`HIGH-2`). Zero brute-force search is involved.

### B.4 Double-DQN Network, Replay Buffer, Masking, and Update Equations
- **Architecture:** `QNetwork(nn.Module)` in `float32`:
  - Operative V2 MLP (`dueling=False` per `configs/agents/ddqn.yaml`): `Linear(48, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 256)`. A 55-input MLP is only the proposed Option B architecture after R3-D7 approval.
  - Optional Dueling head (`dueling=True`): `V(s): 128 -> 1`, `A(s, a): 128 -> 256`, with mean subtraction strictly over **legal** actions supplied by `mask ∈ {True, False}^{B × 256}`:
    $$Q(s, a) = V(s) + A(s, a) - \frac{\sum_{a': \text{mask}[a']} A(s, a')}{\sum_{a': \text{mask}[a']} 1}$$
    (guaranteed denominator `>= 1` by invariant `R3-D1`).
- **Safe Invalid-Action Masking (`R3-D3`):**
  Both `act` and `learn` verify `mask.any(axis=-1).all()` and replace illegal logits with finite sentinel `-1e9` (`float32`), avoiding masked-value NaNs and guaranteeing illegal actions are never selected by `argmax`.
- **Replay Buffer (`H-5`):**
  Pre-allocated NumPy ring buffer (`capacity = 50,000`) stores state vectors, action masks, actions, rewards, next states, next action masks, and separate `terminated` / `truncated` flags. The V2-compatible baseline path uses states/next states `float32[cap,48]` and no availability arrays; its bounded feature encoding remains unresolved as stated in §B.2 and §R3-D7. The proposed Option B adds `bool[cap,7]` availability metadata and 55-value states only after R3-D7 approval. No object dtype is permitted.
  The earlier `49,000,000 B ≈ 46.73 MiB` estimate applies only to the proposed Option B layout before array/container overhead; it is not an operative memory contract or measured RSS result.
- **Double-DQN Target & Loss:** Given mini-batch of size `B = 64`:
  $$a^*_i = \arg\max_{a' : \text{next\_mask}_i[a']} Q_{\text{online}}(s'_i, a'; \phi)$$
  $$y_i = r_i + \gamma (1 - \text{terminated}_i)\, Q_{\text{target}}(s'_i, a^*_i; \phi^-)$$
  $$\mathcal{L}(\phi) = \frac{1}{B}\sum_{i=1}^{B} \mathrm{Huber}_{\delta=1}\!\big(Q_{\text{online}}(s_i, a_i; \phi) - \mathrm{stop\_grad}(y_i)\big)$$
  Optimised with `Adam(lr=1e-3)` and `clip_grad_norm_(online.parameters(), 10.0)`; hard target copy `target <- online` every `target_sync = 500` gradient steps.
- **Exploration (`act`):** With probability `ε` (annealed linearly over episodes `1.0 -> 0.05` across `eps_frac = 0.4` of training episodes; `0.0` at eval), sample uniformly from `{a : mask[a]}` with `DDQNAgent`'s dedicated `np.random.Generator`; else pick first `argmax` over `{a : mask[a]}` (deterministic lowest-index tie break).

---

## 4. Section C: Adaptive Circuit Grammar, Action Masking, and Routing

### 4.1 Canonical 256-Slot Action Table (`CircuitAction`, `build_action_table`)
For `n` qubits (`1 ≤ n ≤ QUBIT_CAP_HARD = 14`) and `allowed_edges = sorted({(min(u, v), max(u, v)) for u, v in E_device(topology, n) if |J_{min(u,v), max(u,v)}| > 1e-12})` (for `"all_to_all"` / `no_mask`, `E_device` is complete graph `K_n`):
- Index `0`: `CircuitAction("STOP")`
- Index `1`: `CircuitAction("SET_INIT_ZERO")`
- Index `2`: `CircuitAction("SET_INIT_H")`
- Index `3`: `CircuitAction("SET_INIT_ONEHOT")`
- Indices `4 + 3*q + {0, 1, 2}` for `q = 0..n-1`: `ADD_RX(q)`, `ADD_RY(q)`, `ADD_RZ(q)` (`3n` actions)
- Indices `4 + 3*n + 2*e + {0, 1}` for `e = 0..len(allowed_edges)-1`: `ADD_CNOT(a, b)`, `ADD_CZ(a, b)` (`2|E_allow|` actions)
- Padding `[len(table) : 256]`: `build_action_table` returns the active list `table` of length `4 + 3n + 2|E_allow| ≤ 256` (`M-3` / Gate 6 *"table size ≤ 256"*), while `action_mask` returns fixed shape `(A_MAX,) = (256,)` `bool` with `mask[len(table):] = False`.

**Maximum Index Bound Verification:**
At `n = 14` (`|E| ≤ 91`): `4 + 3(14) + 2(91) = 228 ≤ 256 = A_MAX`. For `n ∈ {6, 9, 12}` on all-to-all (`|E| ∈ {15, 36, 66}`), sizes are `52, 103, 172 ≤ 256`.

### 4.2 Mask Rules and Completeness Proof (`R3-D1`)
Require `budget.max_gates >= 1`, `n >= 1`, `eff_max_gates = min(budget.max_gates, K_MAX_GATES)`:
1. Before init (`not init_chosen`): ONLY indices `{1, 2, 3}` are `True`; all others `False`. After init (`init_chosen`): indices `{1, 2, 3}` are `False`.
2. `ADD_*` legal iff `init_chosen` and `len(spec.ops) < eff_max_gates`, subject to:
   - **No-repeat entangler:** `ADD_CNOT(a, b)` / `ADD_CZ(a, b)` is `False` if `last_op` has the exact same `(kind, wires)`.
   - **Reachability safeguard (`R3-D1`):** `ADD_CNOT` and `ADD_CZ` are `False` whenever `spec.n_params() == 0 and len(spec.ops) >= eff_max_gates - 1`.
3. `STOP` (idx `0`) legal iff `init_chosen and spec.n_params() >= 1`.
4. Indices `[len(table) : 256]` are unconditionally `False`.

**Proof of Unconditional Non-Empty Mask (`sum(mask) >= 1`):**
- At step 0 (`not init_chosen`): indices `{1, 2, 3}` are `True` (`sum = 3`).
- After init while `k = len(spec.ops) < eff_max_gates`: all `3n >= 3` rotation actions `ADD_R{X,Y,Z}(q)` are `True`.
- At `k = eff_max_gates - 1`: either `spec.n_params() >= 1` already, or `spec.n_params() == 0`, in which case Rule 2b (`R3-D1`) disables all entanglers so only parametrised rotations (`3n >= 3`) remain legal; any legal transition increments `n_params` to `1`.
- Thus whenever `k == eff_max_gates` is reached, `spec.n_params() >= 1` holds unconditionally and `STOP` (idx `0`) is `True` (`sum >= 1`). QED.

### 4.3 Integration with Policy A Dynamic Routing (`route_sequence`)
The DDQN controller delegates 100% of routing and gate counting to Phase 5's `circuit_counts(spec, qp, device=device)` (`src/qrapid/quantum/resources.py`):
- `init_n_2q` and `init_depth` (including Policy A SWAP decomposition for `onehot_w` on sparse couplings) are charged cleanly when `SET_INIT_*` executes, never double-counted on subsequent `ADD_*` steps.
- Physical `n_1q`, `n_2q`, and `depth` from `circuit_counts` feed `ddqn_state`, `ddqn_reward`, and `NoisyEngineWrapper` (via `build_fast_engine_for_device`), while shot samples `sample_bitstrings(...)` from `FastSimEngine` / `NoisyEngineWrapper` are decoded directly in logical qubit order (`decode_bits`, no `unpermute_samples` step `HIGH-2`).

---

## 5. Section D: Reward Design and Telescoping Proof (shot-based `R_obs` only)

### 5.1 Unified `ddqn_reward` Contract (`H-6`)
```python
def ddqn_reward(
    prev: ShotStats,
    cur: ShotStats,
    deltas: ResourceDelta,
    terminal: bool,
    cfg: DDQNRewardConfig,
    kind: Literal["obs", "priv"],
    oracle_gap: float | None = None,
) -> float:
```
This preserves the exact V2 §14.9 helper signature for compatibility. Phase 6 training may call this helper only as `kind="obs", oracle_gap=None`; the environment and controller do not expose a reward selector or oracle argument. `kind="priv"` is forbidden in Phase 6 training and deployment, and any non-`None` `oracle_gap` on a Phase 6 path raises `ContractError`. The observable `R_obs` calculation still uses the deployable greedy baseline fixed before the episode.

### 5.2 Deployable Reward `R_obs` (shot-based only)
Define:
$$\hat{q}(\text{stats}) = \begin{cases} \mathrm{clip}\!\left(\frac{\text{greedy\_obj} - \text{stats.best\_feasible\_objective}}{\text{obj\_scale}},\; -1,\; 1\right) & \text{if } \text{stats.best\_feasible\_objective is not None and greedy\_obj is not None} \\ 0.0 & \text{otherwise} \end{cases}$$
Step reward:
$$r_k^{\text{shaping}} = w_1 \Delta U_{e,k} + w_2 \Delta U_{p,k} + w_3 \Delta U_{q,k} - w_4 \frac{\Delta \text{depth}_k}{k_{\max}} - w_5 \frac{\Delta n_{2q,k}}{k_{\max}} - w_6 \frac{\Delta \text{evals}_k}{\text{max\_evals}}$$
Terminal addition (iff `terminal == True`):
$$r_T^{\text{term, obs}} = \begin{cases} +w_T \hat{q}_T & \text{if } \text{cur.best\_feasible\_objective is not None} \\ -w_F & \text{otherwise} \end{cases}$$
Defaults (`configs/agents/ddqn.yaml`): `w=(1.0, 0.5, 1.0, 0.2, 0.4, 0.2), w_T=2.0, w_F=1.0`.

For measured features, define reward potentials as zero while unavailable and as their measured values once available: `U_e=1-e_best` when energy is available; `U_p=p_feas` when feasibility is available; `U_q=q_hat` when a feasible sampled assignment exists. Initial potentials are zero because observations are unavailable, not because sentinel values are treated as measurements.

**Telescoping Theorem:** Given initial potentials `(U_e,U_p,U_q,depth,n2q,evals)=(0,0,0,0,0,0)` and monotone Policy A resource increments (`circuit_counts` preserves routed prefixes under ASAP depth):
$$\sum_{k=1}^{T} r_k^{\text{shaping}} = w_1 (1.0 - \hat{e}_{\text{best}, T}) + w_2 \hat{p}_{\text{feas}, T} + w_3 \hat{q}_T - w_4 \frac{\text{depth}_T}{k_{\max}} - w_5 \frac{n_{2q, T}}{k_{\max}} - w_6 \frac{\text{evals}_T}{\text{max\_evals}}$$
holds with each measured terminal potential substituted for its corresponding final value and zero for measurements still unavailable. It is an identity for the **undiscounted algebraic sum** at normal termination (`STOP`, `max_gates`, or `construction_cap`); because DDQN uses `γ=0.98`, the learned discounted return is not itself this telescoped sum. The reward is therefore specified as shaped feedback, not claimed to make the discounted control objective equal to terminal quality.

### 5.3 Oracle Isolation (evaluation only; no oracle-based training)

There is no `R_priv` training arm in Phase 6. Drafts 1–3 described this privileged reward option; Draft 9 proposes removing it from the Phase 6 training design, subject to the formal governance in R3-D11. A separate post-training evaluator may compare frozen checkpoints to an oracle on a locked test set only after training, checkpoint selection, and hyperparameter selection are frozen. It is read-only with respect to checkpoints and cannot write to replay, rewards, gradients, selection manifests, or controller state. Oracle metrics are written only to a separate evaluation artifact that training and deployment never load.

Earlier drafts contained a privileged-reward proposal. That proposal is retained only in the unchanged independent audit and revision-history record; it is not reproduced as an executable or implementable Phase 6 contract here.

## 6. Section E: Training, Curriculum, and Evaluation Protocol

- **Curriculum (`§6.3`):** Training obtains instances only from `split = "train"`; the training entry point has no `unlock_test` option and refuses any instance tagged `val`, `test`, `ood_workload`, or `ood_topology`. Validation uses a separately materialized fixed `val` set. The locked test set is inaccessible to training and selection code.
  - **Stage 1:** `n ∈ {6, 7, 8}` (`A1_tiny` / constrained train pool)
  - **Stage 2:** `n ≤ 10` (`A1_tiny, A2_small, A4_slack, A5_tight`)
  - **Stage 3:** `n ≤ 12` (`QUBIT_CAP_TRAIN`; excludes `A3_max` `n=14` from training per rule `<= 12` in `AGENTS.md` §4)
  - **Curriculum advancement:** Evaluate deterministic `ε = 0` DDQN every `50` episodes on fixed validation instances and a fixed validation device/noise panel. Advance if mean shot-based validation episodic `R_obs` return fails to improve by at least `1e-3` over the previous four checks (`200` training episodes). This rule uses no oracle-derived `norm_gap` or test outcomes.
- **Device/Noise Domain Randomisation (`configs/optimizer_devices.yaml`):** Sample `budget_level ∈ {0, 1, 2}`, `topology ∈ {"all_to_all", "line", "ring", "grid"}`, `p2q ∈ {0.0, 0.001, 0.005, 0.02}`, `p1q = 0.05 * p2q`, `p_ro = 0.01`, `native_2q = "cz"`, `noise_level = 0 if p2q == 0.0 else 1`. Held-out OOD (`heavy_hex_like`, `p2q = 0.05`, `p_ro = 0.02`) is strictly excluded from training.
- **Checkpoint selection:** At each checkpoint, measure mean undiscounted per-episode validation `q̂`-adjusted `R_obs` return on the same fixed validation instance/device/noise panel. Select the greatest validation return. Ties within `1e-12` select the lower mean shot-based energy estimate, then the earlier checkpoint (lower episode number). This preserves the V2 §15.4 criterion: `q̂` is the deployable greedy-relative, shot-derived quantity and no oracle metric is used. Curriculum advancement is a separate plateau rule above; it does not select the checkpoint. Validation panel identities, validation seed, and per-episode action/shot seeds are fixed and recorded before training; test/OOD instances and seeds are disjoint and unavailable to training, checkpoint selection, hyperparameter selection, and curriculum advancement.
- **Checkpointing:** `DDQNAgent.save(path)` persists online/target weights, optimizer, counters, replay buffer and masks, model/environment RNG states, config snapshot and checkpoint episode. The manifest records `config_hash`, `git_hash`, training seed, train split identity/hash, validation instance/device panel hashes, validation `R_obs` return, validation shot-based diagnostics, selection metric/tie-break result, and selected flag. It contains no oracle/test payload, oracle metric, privileged-reward mode, or exact-statevector diagnostic used for selection.
- **Soft Diagnostic Criterion (Gate 6):** Record validation `q̂` / `R_obs` outcomes of trained `vqe_ddqn` versus `random_legal` and `vqe_fixed_hea` in `FINDINGS.md` without fabricating or coercing thresholds. Oracle comparisons are post-training evaluation only and cannot alter checkpoints or hyperparameters.

---

## 7. Section F: Exact Integration Contracts and Reconciled Interfaces

| Symbol & Module | Exact Signature / Shape / Types | Contract & Validation Notes |
|---|---|---|
| `CircuitAction` (`quantum/ansatz.py`, re-exported `agents/features.py` `R3-D6`) | `CircuitAction(kind: Literal["STOP","SET_INIT_ZERO","SET_INIT_H","SET_INIT_ONEHOT","ADD_RX","ADD_RY","ADD_RZ","ADD_CNOT","ADD_CZ"], q: int \| None = None, edge: tuple[int,int] \| None = None)` | Frozen dataclass matching V2 §14.7; `edge = (a, b)` with `a < b`. Zero imports from `qrapid.agents.*` inside `quantum/ansatz.py`. |
| `build_action_table` | `(n: int, allowed_edges: list[tuple[int, int]]) -> list[CircuitAction]` | Validates `1 <= n <= QUBIT_CAP_HARD`, sorted unique edges with `0 <= a < b < n`, asserts `4 + 3*n + 2*len(allowed_edges) <= A_MAX`. |
| `action_mask` | `(spec: AnsatzSpec, table: list[CircuitAction], budget: BudgetLevel, init_chosen: bool, last_op: GateOp \| None) -> np.ndarray[(256,), bool]` | Validates `budget.max_gates >= 1`, enforces `R3-D1`, pads `[len(table):256]` to `False`. |
| `hamiltonian_features` (`agents/features.py`) | `(qp: QuboProblem, greedy_obj: float, device: OptimizerDeviceSpec, spec: AnsatzSpec) -> np.ndarray[(23,), float32]` | Exact V2 §14.9 normative compatibility signature; matches slots `0–15,41–47` and shape `(23,)` `float32`; `greedy_obj` validated finite. An optional `init_chosen` parameter is not part of this operative interface. |
| `ddqn_state` (`agents/features.py`) | V2-compatible baseline: `(qp, spec, shot_stats, budget_used, device, greedy_obj) -> np.ndarray[(48,), float32]`; proposed Option B: same positional arguments plus explicit availability context, returning `np.ndarray[(55,), float32]` | The 48-value V2 contract is the compatibility baseline but has no seven explicit availability indicators and is not equivalent to Option B. The 55-value form is a proposed R3-D7 alternative only; `None` history means unavailable, never a fabricated estimate. |
| `ddqn_reward` (`agents/rewards.py`) | `(prev: ShotStats, cur: ShotStats, deltas: ResourceDelta, terminal: bool, cfg: DDQNRewardConfig, kind: Literal["obs", "priv"], oracle_gap: float | None = None) -> float` | Exact V2 §14.9 compatibility signature. Phase 6 training hardcodes `kind="obs"`, passes `oracle_gap=None`, and rejects privileged use; no caller exposes a reward-mode selector or oracle value. |
| `AnsatzDesignEnv` (`envs/circuit_env.py`) | `AnsatzDesignEnv(instances: Iterable[QuboProblem], device_sampler: Callable[[np.random.Generator], OptimizerDeviceSpec] \| OptimizerDeviceSpec, budget: BudgetLevel, seed: int = 0, *, cfg: DDQNConfig \| None = None, reward_cfg: DDQNRewardConfig \| None = None, shots_state: int = SHOTS_STATE, shots_opt: int = SHOTS_STATE, per_eval_model_s: float = 0.812, sample_mode: Literal["random", "sequential"] = "random", no_mask: bool = False)` with `action_masks(self) -> np.ndarray[(256,), bool]`, `reset(seed=..., options=...)`, `step(action)` | Materializes non-empty train/validation-specific instances; no `oracle_objectives` or reward-mode parameter. Uses device-aware engine with seeded shot-sampling stream; the V2 compatibility baseline is `observation_space = Box(-1.0, 1.0, (48,), np.float32)` without seven explicit availability indicators. The proposed 55-value Option B space is conditional on R3-D7 approval; `action_space = Discrete(256)`. |
| `Transitions` & `DDQNAgent` (`agents/ddqn.py`) | `DDQNAgent(cfg: DDQNConfig, seed: int, *, dueling: bool = False)` with `act(state, mask, epsilon)`, operative V2 `store_transition(s, mask, a, r, s_next, next_mask, terminated, truncated)`, proposed Option B `store_transition(..., feature_availability, next_feature_availability)` only after approval, `learn(batch: Transitions)`, `sample_batch(batch_size) -> Transitions`, `save(path)`, `load(path)` | The V2 48-dimensional replay path has no `feature_availability` or `next_feature_availability` fields: they are not observation dimensions and are absent from operative V2 replay. Option B may add seven-element availability metadata and 55-value states only after R3-D7 approval. Both paths store separate termination/truncation flags. No privileged-reward mode, oracle metadata, test payload, or exact-state diagnostic. |
| `CircuitController` (`agents/circuit_controller.py`) | `CircuitController(mode: Literal["ddqn", "fixed_hea", "fixed_hea_onehot", "random", "e1_warm"], agent: DDQNAgent \| None = None, device: OptimizerDeviceSpec \| None = None, *, layers: int = 2, cfg: DDQNConfig \| None = None, no_mask: bool = False)` with `design(qp, budget, device, rng) -> tuple[AnsatzSpec, int, np.ndarray]` | Exposes `.device` for Phase 5 dependency injection; fixed HEA modes use seeded `theta_warm`; `ddqn` runs deterministic `ε=0` rollout under the construction cap; no oracle or privileged-reward authorization path. |

### Consolidated training termination and deployment safety semantics (R3-D10)

The following matrix is the single source of truth. `terminated` means the MDP reached a normal terminal condition; `truncated` means the episode ended for a time/process limit without a terminal MDP condition. The bootstrap mask is `1 - terminated`, never `1 - (terminated or truncated)`.

| Event | `terminated` / `truncated` and bootstrap | Replay, reward, and logging | Operational classification |
|---|---|---|---|
| Policy `STOP` | `True / False`; bootstrap `0` | Insert the valid transition; emit normal step shaping plus terminal `R_obs`; log episode completion and final design | Normal episode outcome |
| `max_gates` reached | `True / False`; bootstrap `0` | Insert the valid transition; emit normal terminal `R_obs`; log cap reason and final design | Normal episode outcome |
| `construction_cap` reached | `True / False`; bootstrap `0` | Insert the valid transition; emit normal terminal `R_obs`; log evaluation count and cap reason | Normal episode outcome / training-budget exhaustion |
| Configured episode limit reached with a valid current observation | `False / True`; bootstrap `1` | Insert the valid transition with `truncated=True`; emit non-terminal shaping only; log configured-limit reason | Training truncation |
| Training wall-clock safety timeout with a valid current observation | `False / True`; bootstrap `1` | Insert the last valid transition with `truncated=True` and non-terminal shaping; do not synthesize a terminal reward; log measured wall time, limit, seed, and episode | Infrastructure safety truncation |
| Operator/process interruption between valid environment steps | No transition is created because no action/next observation pair exists | Save a checkpoint at the last completed transition/episode; do not synthesize reward, replay entry, or terminal flags; log interruption and resume point | Infrastructure interruption |
| Training backend failure | No ordinary transition; the environment raises a typed failure | Exclude the failed step from replay and reward; log seed, instance/device identifiers, circuit hash, backend error class, and reproducibility data; checkpoint only previously completed work | Infrastructure failure |
| Invalid action | No ordinary transition; raise `ContractError` | Exclude from replay and reward; log action, legal-action-mask hash, state hash, seed, and reason | Contract failure |
| Invalid circuit | No ordinary transition; raise a circuit/contract error before execution | Exclude from replay and reward; log circuit/spec hash, action history, seed, and reason | Contract failure |
| Deployment backend failure | Not part of the training MDP; no replay or reward | Abort quantum execution; use the existing Phase 5 classical fallback and log backend failure plus fallback result | Deployment failure |
| Deployment exception or DDQN wall-clock safety timeout | Not part of the training MDP; no replay or reward | Abort design before VQE; use the existing Phase 5 `solve_round` exception path and log exception/timeout plus fallback result | Deployment safety exit |
| Solver/classical fallback | Not a DDQN transition; no replay or reward | Phase 5 records its existing fallback reason and result; the controller never feeds fallback outcomes back into DDQN training in this phase | Operational fallback |

For replayable truncations, the target is `y = r + γ(1-terminated)Q_target(...)`; `truncated=True` is retained for diagnostics and episode accounting. A training wall-clock timeout therefore bootstraps and is replayable only when a valid current transition exists. An operator interruption may save a checkpoint without synthesizing a transition. Invalid actions/circuits, backend failures, deployment exits, and fallback outcomes are never replayed as fabricated training data. Gate 6 must hand-check each row using separate `terminated` and `truncated` fields.

### Critical Dependency & Import-Isolation Check
`tests/test_phase4_classical_solvers.py:676-702` enforces that modules under `qrapid.{core,envs,allocation,solvers,metrics,baselines}` MUST NOT statically import `qrapid.agents.ddqn`, `extensions`, `surrogate`, or `raqo`.
- `fallback.py` receives `controller` via dependency injection (`hasattr(controller, "design")`), keeping Phase 4 isolation untouched.
- `envs/circuit_env.py` imports only `qrapid.agents.{features,rewards}`, `qrapid.quantum.*`, `qrapid.solvers.heuristics`, and `qrapid.core.*` (never `qrapid.agents.ddqn`).

---

## 8. Section G: Compute and Memory Feasibility (MacBook Air M2, 16 GB RAM, CPU-only)

### Measured values and unmeasured projections

**Measured Phase 0 reference only (`calibration.json`):** FastSimEngine ideal single-circuit evaluations measured `0.094 ms` at `n=6`, `0.180 ms` at `n=9`, `0.587 ms` at `n=12`, and `1.504 ms` at `n=14` on the target Mac. These are not DDQN episode timings and do not include 256-shot sampling, COBYLA bookkeeping, neural-network updates, checkpointing, or validation.

**Training episode budgets:** The DDQN construction cap is `floor(max_evals/2)`: 30, 75, and 150 objective/sampling evaluations for budget levels 0, 1, and 2 (max_evals 60, 150, 300). Each episode trains one Track-A instance with `n≤12`, 256 shots per observation/objective evaluation, and at most 24 ansatz operations; budget level is randomized over `{0,1,2}`. The Phase 0 `ddqn_est_evals_per_episode=170` exceeds the Phase 6 cap at every training budget and is therefore not a valid Phase 6 episode assumption. The Phase 0 derived 0.1499 s/episode and 7.49 minutes/3,000 episodes are retained only as historical projections and are not adopted here.

| Profile | Episodes per training seed | Training seeds (V2 §16.1) | Circuit-evaluation upper bound per episode | Shots per objective/observation evaluation | Qubit/circuit scope | Execution assumption | Runtime status |
|---|---:|---:|---:|---:|---|---|---|
| `smoke` | 100 | 1 | 30 / 75 / 150 by sampled budget level | 256 | curriculum `n≤12`, ≤24 ops | one CPU worker; includes validation/checkpoint overhead | unmeasured; no duration claim |
| `standard` | 3,000 | 3 | 30 / 75 / 150 by sampled budget level | 256 | curriculum `n≤12`, ≤24 ops | one CPU worker per run; seeds run sequentially on laptop | unmeasured; no duration claim |
| `full` | 8,000 | 5 | 30 / 75 / 150 by sampled budget level | 256 | curriculum `n≤12`, ≤24 ops | one CPU worker per run; seeds run sequentially on laptop | unmeasured; no duration claim |

The number of optimizer evaluations actually used per episode depends on action length, budget draw, parametrized actions and validation cadence; record its distribution during Gate 6. For rough projection only, use `T ≈ episodes × (mean objective-evaluation count × measured per-evaluation time + measured learner-update time) + validation/checkpoint overhead`. No end-to-end value is available yet. Do not describe this projection as established runtime performance.
- **Peak Memory Budget (analytical estimate, not Gate 6 measurement):**
  - Measured Phase 0 process footprint (`calibration.json`): `286.8 MiB` (NumPy+SciPy), `409.56 MiB` (PennyLane+PyTorch loaded).
  - The earlier approximately `46.73 MiB` raw replay estimate applies only to proposed Option B (55-value state, explicit availability bits, action masks, and termination flags; §B.4). The operative V2 48-value path has a different, smaller raw-array size and must be measured/recorded separately. Both are analytical estimates, not RSS measurements. Actual peak RSS must be measured at Gate 6. `MEM_CEILING_MB=512 MiB` is the circuit-simulation guard, not the laptop's total-RAM limit.

---

## 9. Section H: Reproducibility, Scientific Validity, Risks, and Open Decisions

### Determinism & Reproducibility Controls
- Zero global RNG (`np.random.seed` / `random.*` banned by cross-cutting AST gate); all sampling passes explicit `np.random.Generator` / `torch.Generator` seeded via `derive_seed`.
- Every training run saves `config_snapshot.yaml`, `manifest.json` (`git_hash`, `config_hash`, `seed`, `stage`, validation `R_obs` return, and selection tie-break), and full checkpoint RNG state so resume after interruption is bit-for-bit reproducible. The manifest contains no oracle-derived training or selection field.
- Slot 40 uses deterministic modelled time (`H-1`), isolating state/policy decisions from wall-clock fluctuations.

### Key Threats & Mitigations
1. **Reward hacking on shallow degenerate circuits:** `w_F = 1.0`, `w_T = 2.0`, and feasibility shaping penalise degenerate `0`-entangler circuits when feasible sampling suffers; honest win/loss outcomes vs `random_legal` and `fixed_hea` are recorded without threshold manipulation.
2. **Continuous optimiser (`COBYLA`) capacity mismatch (`R3-D4`):** SciPy `COBYLA` evaluates a `p + 1`-point simplex; when `p > ev_step = 6`, an unguarded `maxiter` call over-consumes budget. Explicit `_BudgetExhausted` counting guarantees `evals_used <= construction_cap` cleanly.
3. **Simulation-only validity scope:** Synthetic Level-1 noise (`provenance="synthetic"`) evaluates adaptive classical-simulator behaviour only; observed improvements never support hardware-performance or quantum-advantage claims.

### Explicit Open Decisions for Human Approval (`R3-D1` – `R3-D11`)

| ID | Decision Topic | Recommended Resolution |
|---|---|---|
| **`R3-D1`** | **Mask completeness deadlock at `len(ops) == max_gates - 1` when `n_params == 0`** | Mask out `ADD_CNOT` and `ADD_CZ` whenever `spec.n_params() == 0 and len(spec.ops) >= eff_max_gates - 1` (requiring `budget.max_gates >= 1`). Proves `mask.any()` is unconditionally `True` at every reachable state. |
| **`R3-D2`** | **4 vs 5 topology one-hot in DDQN state slots `41–44`** | Encode in-distribution topologies `[all_to_all, line, ring, grid]` in slots `41–44`, and `[0, 0, 0, 0]` for unseen OOD `heavy_hex_like`. Slot `47` encodes graph-intersection density. |
| **`R3-D3`** | **Masked Double-DQN `-inf * 0 = NaN` hazard** | Use finite `-1e9` in `float32` logits for masked illegal actions with explicit `mask.any(-1).all()` assertion. |
| **`R3-D4`** | **`COBYLA` simplex over-budget risk & unified termination** | Wrap inner `AnsatzDesignEnv` objective calls with explicit `_BudgetExhausted` counter ensuring `evals_used <= budget.max_evals // 2` (`rem_cap - 1` before sampling pass), and use separate `terminated = True, truncated = False` fields on all three stopping conditions (`STOP`, `max_gates`, `construction_cap`). |
| **`R3-D5`** | **V2 §14.9 helper signatures (`hamiltonian_features`, `ddqn_state`, `ddqn_reward`)** | Preserve the exact V2 signatures: `hamiltonian_features(qp, greedy_obj, device, spec)`, the six-argument `ddqn_state`, and `ddqn_reward(..., kind, oracle_gap=None)` with Phase 6 hardcoded to `kind="obs", oracle_gap=None`. Any optional `init_chosen` parameter for `hamiltonian_features`, additional availability context, or 55-value return is a separate proposed contract change requiring the applicable ADR, contract-change record, deviation documentation, compatibility/reproducibility analysis, and explicit human approval; none is operative. |
| **`R3-D6`** | **Module placement of §14.7 `CircuitAction`, `build_action_table`, `action_mask` (`HIGH-1`)** | Define directly in `src/qrapid/quantum/ansatz.py` (exact V2 §14.7 module, importing only `BudgetLevel` from `qrapid.core.config` and `A_MAX, K_MAX_GATES` from `qrapid.core.constants`, preserving Gate 5 AST isolation in `test_phase5_quantum_engines_vqe.py:890-921`), and add thin re-exports in `src/qrapid/agents/features.py`. Zero change to existing Phase 5 symbols/behaviour. |
| **`R3-D7`** | **Observation shape, availability and bounded transform (`H-1/H-2`)** | Recommend proposed Option B only: 55 bounded values with seven explicit availability indicators. This is not approved; the unmodified V2 48-value contract remains the compatibility baseline, but it lacks those seven indicators and is not availability-equivalent. The approved bounded encoding for every V2 48-value feature is also unresolved; Option B's encoding must not be silently applied to that baseline. Option A, the modified 48-value availability encoding, is rejected and must not be implemented. The human reviewer must formally decide whether the availability and bounded-encoding limitations are acceptable under V2 or whether Option B should undergo the required governance; Phase 6 implementation remains blocked until that decision. |
| **`R3-D8`** | **Shot-only optimization and observable reward; remove privileged training mode (`B-1/B-2`)** | No oracle-driven reward, exact expectation-driven parameter selection, oracle checkpoint selection or test-set feedback. Phase 6 calls the preserved V2 helper only with `kind="obs", oracle_gap=None`; privileged mode is inaccessible to training and deployment. |
| **`R3-D9`** | **Validation protocol (`H-3`)** | Curriculum advancement uses a separate 200-episode validation-return plateau rule; checkpoint selection uses best fixed-panel validation `R_obs` return (the deployable q-hat-adjusted return), with deterministic tie-breaking. Both exclude test/oracle information. |
| **`R3-D10`** | **Training truncation and deployment exits (`M-2`)** | The consolidated termination matrix defines normal terminations, configured limits, training timeouts/interruption, backend failures, invalid actions/circuits, deployment exceptions, and fallback with separate `terminated`/`truncated`, bootstrap, replay, reward, and logging rules. |
| **`R3-D11`** | **Formal removal of V2 privileged-reward alternatives (`B-1`)** | Before implementation, create an ADR explaining the research-validity rationale for removing `R_priv` from Phase 6, a `CONTRACT_CHANGES.md` entry for the Phase 6 reward-path restriction, a `DEVIATIONS.md` entry identifying the V2 departure, a compatibility/reproducibility impact analysis, and obtain explicit human `PROCEED`. No such artifact is created or approved in Draft 9. |

### Proposed contract revision and approval dependencies (`R3-D7`)

V2 §14.9 fixes `STATE_DIM_DDQN=48` and `Box(-1,1,(48,),float32)`, and that remains the compatibility baseline. It does not provide seven explicit availability indicators and is not availability-equivalent to Option B. The approved bounded encoding for every operative V2 48-dimensional feature is not established unambiguously by the currently inspected governing materials; the Option B table above is proposed only and MUST NOT be silently applied to the baseline. This unresolved bounded-encoding question is a contract blocker requiring explicit human governance resolution before the 48-dimensional path can be called implementation-ready. Draft 9 continues to recommend Option B (55 values) because it preserves all raw feature definitions and distinguishes genuine zeros from unavailable measurements, but it is a proposed contract change only. Before implementation, Option B requires a new ADR (proposed `ADR-0005-phase6-ddqn-observation-contract`), a `CONTRACT_CHANGES.md` entry (next ID `CC-008`) covering state shape, normalization, and network input, a `DEVIATIONS.md` entry for the plan change, explicit mathematical justification and compatibility impact, and Gate 6 tests for transform bounds/monotonicity, finite-input rejection, inverse consistency, availability transitions, model/replay shapes, and checkpoint compatibility. Human `PROCEED` approval is required before implementation; this draft does not approve the change. Option A is rejected and is not an implementation fallback. If Option B is rejected or remains unapproved, the human reviewer must formally decide whether the availability limitation and unresolved V2 bounded-encoding issue are acceptable under the unmodified V2 baseline; implementation remains blocked until that decision and must not silently claim equivalent availability semantics.

---

## 10. File-Level Phase 6 Implementation Plan (After Approval Only)

1. **`src/qrapid/quantum/ansatz.py` (purely additive §14.7 symbols `R3-D6`):** Add `CircuitAction`, `build_action_table`, `action_mask` with zero imports from `qrapid.agents.*` and zero change to Phase 5 functions/dataclasses.
2. **`src/qrapid/agents/features.py`:** Re-export the action-table symbols; implement the unmodified V2-compatible 23 base Hamiltonian/device features and baseline `ddqn_state` `(48,)` `float32` only after the human reviewer resolves both the missing seven availability indicators and the unresolved approved bounded encoding. Implement the proposed `(55,)` availability-augmented Option B only if R3-D7 receives the required governance records and human `PROCEED` approval; Option A's modified 48-value encoding is not an implementation path. No Phase 6 implementation may begin before that human resolution.
3. **`src/qrapid/agents/rewards.py`:** Implement shot-only `ddqn_reward` and availability-aware potentials. No oracle/privileged mode.
4. **`src/qrapid/envs/circuit_env.py`:** `AnsatzDesignEnv(gymnasium.Env)` using `greedy`, `circuit_counts`, `build_fast_engine_for_device`, logical-order `decode_bits`, shot-based COBYLA objective and parameter selection, strict `construction_cap`, `action_masks()`, and deterministic modelled slot-40 `wall_used_s`.
5. **`src/qrapid/agents/ddqn.py`:** `Transitions`, operative V2-compatible `QNetwork` (MLP `48 -> 128 -> 128 -> 256`, optional masked dueling), masked Double-DQN `DDQNAgent`, 50,000-slot replay with action masks and distinct termination/truncation flags, Huber loss, grad clip `10.0`, target sync every 500 gradient steps, full RNG `save`/`load`. The operative V2 replay contains no availability fields; the `55 -> 128 -> 128 -> 256` network and availability metadata/replay are conditional on approved R3-D7 Option B. No implementation may begin while the V2 bounded-encoding blocker remains unresolved.
6. **`src/qrapid/agents/circuit_controller.py` & `agents/__init__.py`:** `CircuitController` with `.device` and `.design(qp, budget, device, rng)`.
7. **`experiments/train_ddqn.py`:** Curriculum (`n in {6,8}`, `<=10`, `<=12`) + device/noise domain randomisation CLI, validation plateau advancement, manifest/config snapshot emission.
8. **`tests/test_phase6_ddqn.py`:** Complete `@pytest.mark.gate6` acceptance and adversarial tests.
9. **Governance Docs:** Before implementation, and only after human approval, create the required ADR, `CONTRACT_CHANGES.md` entry, and `DEVIATIONS.md` entry for approved R3-D7 changes and for the B-1 removal of V2 privileged-reward alternatives. Include compatibility/reproducibility impact analysis and update findings and Phase 6 audit records. No governance record is created or approved by Draft 9.

---

## 11. Gate 6 Acceptance & Verification Matrix

| Test Category | Exact Gate 6 Assertion (`tests/test_phase6_ddqn.py`) |
|---|---|
| **Action table & sizes** | Exact §14.7 indices (`52, 103, 172, 228 ≤ 256`) at `n ∈ {6, 9, 12, 14}`; lexicographical edges; `n > 14` raises `QubitBudgetExceeded` / `ContractError`. |
| **Mask rules & completeness (`R3-D1`)** | Init-first; no post-init `SET_INIT_*`; `STOP` blocked until `n_params >= 1`; entanglers on `E_int ∩ E_dev` only; no repeat entangler; entanglers blocked at `len(ops) == eff_max_gates - 1` when `n_params == 0`; `10,000`-step random legal walk hits `mask.any() == True` in `100%` of reachable states (`eff_max_gates ∈ {1, 4, 24}`). |
| **Determinism & Replay** | Identical seeds + actions yield bit-for-bit identical operative V2 `48`-dim `float32` states, masks, rewards, `AnsatzSpec`, eval counts and `theta_warm`; if Option B is approved, also test its 55-dim states and 7-bit availability vectors. Test both `terminated` and `truncated` target masks. |
| **Availability and bounded observation** | Reject non-finite raw continuous inputs before transformation; verify `T(x)=x/(1+|x|)` is strictly increasing, maps every finite input into `(-1,1)`, has `T(0)=0`, and satisfies `T^{-1}(y)=y/(1-|y|)` on `(-1,1)`. For proposed Option B, check available zero `(0,+1)`, unavailable `(0,-1)`, and available nonzero `(T(x),+1)`; for the unmodified V2 baseline, record that no seven explicit availability indicators exist, do not apply Option B encoding, and do not claim bounded implementation readiness until human governance resolves the approved 48-dimensional encoding. Check Boolean false/true as `-1/+1`; initialized one-hot bits as `-1/+1`; pre-initialization neutral vector exactly `[0,0,0]`; in-distribution topology one-hot bits as `-1/+1`; unknown OOD topology exactly `[0,0,0,0]`; all features under test in `[-1,1]`; and the human-approved shape/Gymnasium/network/replay compatibility. |
| **Shot-only objective / no exact-state leakage** | Instrument the inner optimizer so every selected `theta` is selected from a 256-shot objective record only. An exact-expectation diagnostic hook that is patched to raise must not be called by training. With an identical fixed shot tape and environment seed, changing/disabling isolated exact diagnostic outputs leaves parameters, next states, rewards, actions, replay and checkpoint-selection results identical. |
| **Oracle and split isolation** | Training constructor has no oracle arguments; reject any non-train instance or test-unlock request. Paired environments with identical train/validation data and shot streams but different inaccessible oracle/test payloads produce identical training traces, rewards, gradients, checkpoints, curriculum decisions and checkpoint selections. Oracle evaluation artifacts are not importable/readable by training or selection paths. |
| **Reward telescoping (`R_obs`)** | On each episode, the *undiscounted algebraic sum* of potential-difference terms equals the sum of measured terminal potentials minus initial zero potentials; unavailable measurements contribute zero. Resource deltas match final Policy A counts. Do not assert equivalence to the discounted DDQN return. |
| **Double-DQN & Dueling math** | Hand-computed transition `(s, mask, a, r, s', next_mask, terminated, truncated)` matches `online`/`target` masked Double-DQN Huber loss within `1e-5`, using bootstrap mask `(1 - terminated)` (including `dueling=True` and `-1e9` zero-NaN check). |
| **Target sync, replay & checkpoint** | Target network invariant through `499` updates, matches online bit-for-bit at step `500`; `save`/`load` reproduces subsequent `act` & `learn` identically. |
| **`solve_round` & budget integration** | `CircuitController(mode="ddqn").design(...)` honours `construction_evals <= budget.max_evals // 2` even when `n_params > ev_step`; integrates cleanly into `solve_round` preserving `make gate-4` import isolation. |
| **Validation rules and smoke** | Fixed validation seeds produce deterministic `R_obs` return; checkpoint selection follows greatest validation return with declared tie-break; curriculum advancement follows the separate 200-episode return plateau rule; changing the locked test payload cannot change either decision. A 100-episode seeded smoke run produces finite losses and a manifest with no oracle selection fields. |
| **Termination, truncation, and deployment exits** | Hand-compute targets: termination disables bootstrap; truncation with a valid final observation bootstraps; safety abort/exception/action-contract failure add no training replay. Deployment failures reach only the documented Phase 5 classical fallback path. |

**Planned Verification Commands:**
- `make gate-0` through `make gate-5`
- `make gate-6` (`.venv/bin/python -m pytest -q -m "gate6" --maxfail=1 -p no:cacheprovider`)
- `.venv/bin/python -m pytest -q -m "review" -p no:cacheprovider`
- `make test`

---

## 12. Audit & Approval Block

- **Audit Status:** Draft 9 corrected against `docs/reviews/R3_INDEPENDENT_REVIEW.md` (`REVISE`) and the fresh Draft 8 independent audit (`REVISE`); awaiting another fresh independent read-only audit. The original audit is unchanged.
- **Implementation Status:** **STOPPED (Design Only)** — Zero Phase 6 implementation files written.
- **Decision:** PENDING
- **Reviewer:** Pending human approval
- **Date:** 2026-12-16
