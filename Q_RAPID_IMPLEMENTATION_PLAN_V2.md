# Q-RAPID / RAQO — Implementation Plan V2 (Research-Grade Revision)

**Project:** Q-RAPID — Reinforcement Learning-Based Adaptive Quantum Optimization for Resource Allocation in Quantum Cloud Environments (integrated algorithm: RAQO, the Reinforcement-Adaptive Quantum Optimizer)
**Target machine:** MacBook Air M2, 16 GB unified memory, macOS (arm64) — simulation-first, local, no paid services
**Executing agent:** Google Antigravity (autonomous, phase-gated, human review checkpoints)
**Plan version:** V2 · 15 December 2026 · supersedes `IMPLEMENTATION_PLAN.md` (V1, which ended at §6.11; see the separate change log `Q_RAPID_IMPLEMENTATION_PLAN_V2_CHANGELOG.md`)
**Normative language:** MUST / MUST NOT / SHOULD are used as in RFC 2119. Where a value is marked *(measure)* it is a planning estimate that Phase 0 or the named phase must replace with a measurement.

---

## 1. Executive summary

Q-RAPID is a **hierarchical, feedback-driven hybrid optimisation framework** for Quantum-as-a-Service (QaaS) resource management. It separates three coupled decisions that are usually studied in isolation:

| Layer | Decision maker | Decides | Time scale |
|---|---|---|---|
| **A. Cloud orchestration** | PPO agent | provisioning adjustment, routing strategy (objective preset + classical/quantum route), scheduling policy, optimisation budget | one decision per simulator tick |
| **B. Allocation optimisation** | Allocation model → QUBO/Ising → VQE (with CP-SAT fallback) | the job-to-backend assignment for the current window of ≤ 4 jobs | once per tick, ≤ 14 qubits |
| **C. Quantum-circuit adaptation** | DDQN agent (discrete) + classical optimiser (continuous) | circuit initialisation and ansatz structure; rotation angles | inside each layer-B call |

Execution feedback (realised cost, latency, SLA outcomes, fidelity, solver telemetry) flows back to retrain layers A and C and to recalibrate the solver-performance surrogate.

**What V2 adds over V1 (summary; full list in the change log).** (1) A complete plan — V1 stopped at §6.11. (2) A corrected, explicit information-availability model: no agent sees oracle or exact-statevector quantities. (3) A redesigned PPO training surrogate (learned, uncertainty-aware, audited, never used as evidence). (4) A richer backend/noise model with provenance labels. (5) Uncertainty-aware, non-double-counting objective and reward definitions with signed provider profit. (6) QAOA with explicit gate accounting. (7) Three optional extension modules E1–E3 with their own experiments. (8) Config-level train/validation/test splits, paired traces, and a pre-registered analysis plan. (9) Design-review checkpoints, ADRs and a deviation log.

**Milestones.** M1 = classical baseline system complete (end of Phase 4). M2 = baseline Q-RAPID prototype complete and benchmarked (end of Phase 10). M3 = optional extensions E1–E3 evaluated (Phase 11). Extensions MUST NOT start before M2.

**What this plan does not promise.** No quantum advantage, no real-hardware validation, no result before it is measured. Simulated quantum wall-clock time is never presented as evidence about quantum hardware speed.

---

## 2. Research objective and defensible contribution

### 2.1 Research objective

Design, implement and evaluate — in a reproducible local simulation — a feedback-driven QaaS resource-management stack in which (A) a reinforcement-learning orchestrator, (B) a variational-quantum allocation solver and (C) a reinforcement-learning circuit-structure controller adapt jointly to non-stationary workloads, backend noise, connectivity, prices and SLA requirements.

### 2.2 Research questions and hypotheses

Hypotheses are *testable statements, not expected results*. Each maps to experiments in §16 and the traceability matrix in §22.3.

| ID | Question | Null-relevant comparison |
|---|---|---|
| RQ1 | Does learned orchestration improve client and provider outcomes under non-stationary conditions? | S1 vs S2; S3 vs S5; S4 vs S6 |
| RQ2 | Does DDQN-selected ansatz structure improve feasibility, allocation quality or circuit cost over fixed ansatzes under matched evaluation budgets? | Track A; S3 vs S4; S5 vs S6 |
| RQ3 | Is the VQE route competitive with classical solvers on allocation quality when budgets are matched, and what is its overhead? (No advantage claim.) | Track A; S2 vs S5/S6 |
| RQ4 | Does execution feedback improve performance? | S6 vs S7 |
| RQ5 | Does the DDQN controller change its ansatz choices when backend noise or connectivity changes? | Adaptivity experiment §16.6 |
| RQ6 | E1: does constraint-aware, fidelity-informed warm start improve convergence or quality? | E1 ablation §11.1 |
| RQ7 | E2: do graph-attention encoders generalise better to unseen workloads/topologies than MLPs? | §11.2 |
| RQ8 | E3: does Pareto/bargaining selection improve trade-off quality and fairness over fixed weighted sums? | §11.3 |
| RQ9 | Is the learned solver-performance surrogate faithful enough to train PPO, and what is the sim-to-real gap? | §16.7 |

### 2.3 Defensible contribution statement

The individual ingredients are **not new**: RL-based fidelity-aware orchestration (e.g. QFOR, DRLQ, QRLQ), multi-objective quantum-cloud scheduling (e.g. Qonductor, QCOEM), VQAs for cloud/edge allocation (Mastroianni et al., IEEE TQE 2024) and RL-based ansatz design for QUBO (e.g. RLVQC, CRLQAS) all exist (see `Q-RAPID_Literature_Review.xlsx`). The proposed contribution is a **specific cross-layer adaptation problem**: the quantum optimiser is *itself a schedulable, noisy, budgeted resource* inside the provisioning loop, so orchestration decisions (route, budget) and circuit-design decisions (init, structure) interact through feasibility probability, solution quality, modelled latency and cost. Whether adapting these layers jointly helps is an empirical question; this plan builds the instrument to answer it, including the possibility that it does not.

Required wording discipline in all generated documents: "we study", "we propose", "we measure". Forbidden: "first", "novel combination proven", "quantum advantage", "outperforms" without a cited, budget-matched, statistically supported result.

---

## 3. Scope and non-goals

**In scope:** simulator; allocation model; QUBO/Ising; statevector VQE and QAOA baselines; DDQN; PPO; CP-SAT/greedy/local-search baselines; solver-performance surrogate with audit; API; dashboard; MLflow; benchmark pipeline with splits, traces, statistics and plots; optional modules E1–E3.

**Non-goals:** real-QPU execution (optional, post-M3, outside this plan); paid or cloud services; GPUs; instances above the qubit caps; any claim of speed-up from simulated runs; production-scale scheduling.

**Scale caveat that governs interpretation:** the ≤ 14-qubit cap forces a *windowed, myopic* formulation (≤ 4 jobs per round). Results describe small-window allocation under a simulator, not production QaaS. To expose the cost of windowing, §10 adds an *unwindowed* classical reference (`cpsat_full_queue`).

---

## 4. End-to-end architecture

### 4.1 Layered control structure

```text
                         ┌──────────────── FEEDBACK (slow loop: per tick / per episode) ────────────────┐
                         │  realised cost · latency · SLA outcome · fidelity · utilisation · solver telemetry
                         ▼                                                                               │
 ┌────────────────────────────────┐   routing, budget, policy    ┌──────────────────────────────────────┴──┐
 │ A. ORCHESTRATION  (PPO)        │ ───────────────────────────► │ QaaS SIMULATOR (backends, queue, noise,  │
 │ obs: ObservableState (64-d)    │   provisioning mask y_t      │ prices, outages, traces)                 │
 └──────────────┬─────────────────┘                              └──────────────▲───────────────────────────┘
                │ preset, policy, route, budget level                            │ schedule (job → backend)
                ▼                                                                │
 ┌────────────────────────────────┐   QuboProblem / IsingProblem   ┌─────────────┴────────────────────────┐
 │ B. ALLOCATION OPTIMISATION     │ ─────────────────────────────► │ C. CIRCUIT ADAPTATION                 │
 │ window → instance → QUBO/Ising │ ◄───────────────────────────── │ DDQN: init + ansatz structure (48-d)  │
 │ decode → rank → feasibility    │   AnsatzSpec, warm θ           │ COBYLA/Adam: continuous θ             │
 │ CP-SAT / greedy fallback       │                                │ VQE energy loop (fast inner loop)     │
 └────────────────────────────────┘                                └───────────────────────────────────────┘
```

### 4.2 Three clocks and two feedback loops

1. **Decision epoch (tick, 60 simulated seconds):** PPO acts once; layer B solves one window; the simulator executes and advances.
2. **Design loop (≤ `K_MAX_GATES` = 24 DDQN steps):** inside layer B/C, one gate/init per step with a short inner VQE refinement per step.
3. **Optimisation loop (≤ `max_evals` circuit evaluations):** the classical optimiser tunes θ.

*Fast feedback* (within a round): shot-estimated energy and feasible-sample fraction drive DDQN observations and rewards. *Slow feedback* (across ticks): realised execution outcomes drive PPO rewards, monitor estimates, surrogate recalibration and retraining triggers.

### 4.3 Per-tick sequence (normative)

1. Simulator emits `ObservableState` (monitor estimates with uncertainty; **no** hidden truth, oracle or exact statevector data).
2. PPO selects `a = (a_prov, a_preset, a_policy, a_budget, a_route)`.
3. Provisioning rule maps `a_prov` to the active mask `y_t`; the simulator applies it (and charges provisioning cost).
4. `build_instance` orders the queue by `a_policy`, applies uncertainty-aware eligibility, prunes options, and selects a window with `qubit_count(window) ≤ cap` (slack bits included).
5. If `a_route = classical` → CP-SAT. Else: QUBO → Ising → `CircuitController.design` (DDQN or fixed ansatz) → VQE → sampling → decode/rank → best *feasible* candidate, with fallback rules (§10.3).
6. The simulator executes the chosen assignments, advances one tick, and returns realised outcomes and rewards.
7. Telemetry (`SolverTelemetry`) is appended to the next observation; transitions are logged for training and surrogate recalibration.

### 4.4 Optional modules (disabled by default)

E1 (warm start), E2 (graph encoders), E3 (Pareto/Nash selection) attach at defined hooks (§11) and are switched on only via `configs/extensions/*.yaml`. The baseline MUST pass all gates with every extension disabled.


---

## 5. Mathematical formulation

### 5.1 Notation and conventions

Window of `N` jobs, `M` candidate backends (after eligibility), `E_i` the pruned option set of job `i`, `o ∈ E_i ∪ {DEFER}`. Binary variables `x_{io}`. Qubit/variable ordering is MSB-first (§14.1). Spin map `x = (1 − Z)/2`, i.e. `z = 1 − 2x`.

### 5.2 Per-option quantities (planning, uncertainty-aware)

For job `i` on backend `j`, with slack `S_i = deadline_i − now > 0`:

```
exec_s      = shots · t_shot_j · (1 + depth/200) · τ_ij          (τ_ij ~ LogNormal(0, σ_t,j); planning uses the mean exec_s and σ_exec)
completion  = now + wait_est_j + opt_latency + exec_s/60          (wait_est_j from the monitor; σ_c² = σ_wait² + σ_exec²)
p_late      = 1 − Φ((deadline − completion)/σ_c)                  (Φ standard normal CDF)
f̂_ij        = (1 − p1q_est)^{n_1q·ρ_j} · (1 − p2q_est)^{n_2q·ρ_j} · (1 − p_ro_est)^{n}      (ρ_j ≥ 1 routing-overhead factor, §8.3)
σ_f         = delta-method standard deviation from the monitor's error-rate uncertainty
p_fid       = Φ((f_min,i − f̂_ij)/σ_f)                            (probability fidelity falls below the SLA floor)
p_budget    = P(client_cost > budget_i)                           (cost scales with exec_s)
p_viol      = 1 − (1 − p_late)(1 − p_fid)(1 − p_budget)           (independence assumed — documented approximation)
```

**Uncertainty-aware eligibility (chance constraints).** Pair `(i,j)` is eligible iff the hard checks of §7.4 pass **and** `p_late ≤ τ_late`, `p_fid ≤ τ_fid`, `p_budget ≤ τ_budget` (defaults 0.25 each; sensitivity-tested). Predicted violation probability `p_viol` and the realised violation outcome are logged separately (§16.8 reports calibration: Brier score and reliability curves).

### 5.3 Normalised planning cost (one SLA-penalty term only)

```
Ĉ  = E[client_cost]/budget_i            L̂  = (completion − now)/S_i  (clipped to [0, 1.5])
Ê  = energy/E_ref                       Q̂  = 1 − f̂_ij               (fidelity *quality preference* beyond the SLA floor; not a penalty)
P̂  = clip(profit_ij/client_cost_ij, −1, +1)    (SIGNED provider margin; negative margins are preserved, never clipped to 0)
Û  = consolidation bonus ∈ [0,1] (busy-slot fraction after assignment)
raw_cost[i][o] = α·Ĉ + β·L̂ + γ·Ê + δ·Q̂ + ε·p_viol − η·P̂ − ζ·Û
defer_cost[i]  = 1 + 0.5·(prio_i − 1)/2 + 0.5·min(1, (now − arrival_i)/(deadline_i − arrival_i))
```

`p_viol` is the **only** SLA-penalty term in the planning objective. `L̂` is a latency preference (continuous), `Q̂` a quality preference; neither is an SLA-violation proxy, and the V1 `V̂` proxy is removed.

### 5.4 Provider economics (signed, decomposed)

```
Revenue_t     = Σ_{jobs completed at t} client_cost
OpCost_t      = Σ op_cost_j · exec_s  +  energy_price · Σ energy
ProvCost_t    = Σ_{j provisioned} prov_cost_per_tick_j            (charged every tick, busy or idle)
Refund_t      = ρ_ref · Σ_{executed jobs that violate SLA} client_cost      (a transfer: −Refund for provider, +Refund to client)
Profit_t      = Revenue_t − OpCost_t − ProvCost_t − Refund_t       (signed; can be negative)
```

Jobs that expire in the queue generate no revenue and no refund; they count as one violation. A violation event enters (i) the monetary transfer `Refund` (opposite signs for the two parties) and (ii) **one** client-side non-monetary penalty `w_s·1[violation]` in the client reward. It enters nowhere else.

### 5.5 Joint objective and PPO reward

```
r^C_t = −[ w_c·Ĉ^net_t + w_l·L̂_t + w_s·V_t + w_q·Q̂_t ]                   (client; per-resolved-job means, 0 if none resolved)
r^P_t = + w_p·P̃_t + w_u·Û_t − w_e·Ê_t − w_o·T̂_opt,t                       (provider)
r_t   = clip( λ·r^P_t + (1 − λ)·r^C_t , −10, +10 ),   λ = 0.5 by default
```

Symbols: `Ĉ^net = (client_cost − refund)/budget`; `L̂ = (completion − arrival)/(deadline − arrival)` clipped to [0, 2]; `V_t` = fraction of jobs resolved at `t` that violated SLA (including expiries); `Q̂ = 1 − realised fidelity`; `P̃_t = clip(Profit_t/S_P, −5, +5)` with scale `S_P` = median FCFS revenue per tick in `steady` (from calibration; **signed clip, negative profit penalised**); `Û_t = busy_slot_ticks/provisioned_slot_ticks`; `Ê_t = energy_t/E_scale`; `T̂_opt,t = min(1, opt_latency_ticks/T_ref)`. Default weights `w_c=1.0, w_l=0.5, w_s=2.0, w_q=0.3, w_p=1.0, w_u=0.3, w_e=0.1, w_o=0.3`, hyper-parameters tuned **on validation traces only**.

### 5.6 QUBO

```
E(x) = xᵀQx + offset
     = Σ_k cost_k x_k                                                    (economic, shifted per job so cost_k ≥ 0)
     + A · Σ_i ( 1 − Σ_{k∈G_i} x_k )²                                    (one-hot assignment, DEFER is a member of G_i)
     + B · Σ_{(i,i',j) conflict} x_{ij} x_{i'j}                           (pairwise capacity, when exact)
     + B · Σ_{j∈S} ( Σ_i q_i x_{ij} + Σ_b 2^b s_{jb} − Q_j )²             (slack capacity for the backends in S)
```

Penalty rule `A = κ_A·c_max`, `B = κ_B·c_max`, `c_max = max_k cost_k`. **Lemma (feasible-optimum preservation, pairwise-capacity mode).** If `allow_defer`, all `cost_k ≥ 0`, `κ_A > 1` and `κ_B > 1`, every infeasible `x` has a strictly lower-energy state obtained by a finite sequence of single-variable changes that never creates a new violation; hence every global minimiser of `E` is feasible and, among feasible states, `E = Σ_k cost_k x_k`. *Proof sketch:* (i) a group with no selected variable: select DEFER, ΔE = cost_defer − A ≤ c_max − A < 0, no capacity effect. (ii) a group with `m ≥ 2` selected: unselect one, assignment penalty falls by `A(2m−3) ≥ A`, cost does not increase, pairwise penalties do not increase. (iii) a capacity-conflicting pair: move one job to DEFER, ΔE ≤ −B + c_max < 0, assignment penalty unchanged. Each move reduces the number of violated constraints and none creates one. ∎ The lemma does **not** cover slack-encoded capacity (a single flip can increase the squared slack term); slack mode is validated by brute force (§20, Gate 3) and by the offline tuner only.

### 5.7 Ising Hamiltonian

With `a_k = Q_kk`, `b_kl = Q_kl` (k<l), `c₀ = offset`:
`h_k = −a_k/2 − (1/4) Σ_{l≠k} b_{kl}`, `J_kl = b_kl/4`, `offset_Ising = c₀ + Σ_k a_k/2 + Σ_{k<l} b_kl/4`; `H_P = Σ h_k Z_k + Σ_{k<l} J_kl Z_k Z_l + offset_Ising·I`. Golden vector in §9.2.

### 5.8 VQE objective and metrics (what is and is not "quality")

VQE minimises `E(θ) = ⟨ψ(θ)|H_P|ψ(θ)⟩ = Σ_b p_θ(b) e_b` (`e_b` = QUBO energy of basis state `b`). Low `E(θ)` is **not** a good allocation: the penalised energy mixes feasible and infeasible mass. Reported separately, always:

| Metric | Definition |
|---|---|
| Expected energy | `E(θ)` (analytic in the ideal-simulation mode; shot estimate in `shot` mode) |
| `p_alloc_feas` | `Σ_{b: decoded allocation feasible} p_θ(b)` (slack bits ignored) |
| `p_qubo_consistent` | `Σ_{b: allocation feasible and slack bits consistent} p_θ(b)` (equals `p_alloc_feas` if no slack) |
| Best feasible sampled allocation | `argmin objective` over feasible decoded samples (top-64 unique of `shots_final` shots) |
| Optimality gap | `obj(x_q) − obj(x*)`; normalised `norm_gap = gap / (N·c_max)`; `x*` from brute force/CP-SAT (**evaluation only**) |
| Gap vs greedy | `(obj(greedy) − obj(x_q))/(N·c_max)` (observable; positive = better than greedy) |
| Shots | `shots_final` (+ `shots_state` × steps for DDQN features, + `shots_in_loop` if used) |
| Circuit evaluations | every call that executes a circuit/probability pass, including DDQN per-step passes |
| Depth, `n_1q`, `n_2q` | from `AnsatzSpec` incl. initialisation cost and, for QAOA, decomposition and routing estimates (§14.7) |
| Wall-clock (laptop) | measured; for overhead analysis only |
| Modelled latency | `n_evals · t_eval_model` (§7.6); used inside simulated time; **not** laptop time |

**Termination (VQE):** stop at the first of: (a) `n_evals ≥ max_evals`; (b) laptop wall-clock ≥ `time_limit_s` (safety); (c) convergence — best normalised energy improved by < `tol=1e-4` over the last `patience=20` evaluations; (d) DDQN `STOP` (design phase only).

### 5.9 Statevector memory (corrected)

`M(n) = 16 · 2ⁿ` bytes for a `complex128` statevector (16 B per amplitude).

| n | M(n) |
|---|---|
| 9 | 8 KiB |
| 12 | 64 KiB |
| 14 | 256 KiB (262,144 B) |
| 20 | 16 MiB |
| 24 | 256 MiB |
| 26 | 1 GiB |
| 28 | 4 GiB |
| 30 | 16 GiB (exceeds usable RAM) |

Peak memory is **not** `M(n)`. Planning model (conservative initial factors, *(measure)* in Phase 0):

```
peak(n, g, mode) = w_sim·M(n)  +  [mode == "backprop"]·g·M(n)  +  3·8·2ⁿ  +  n·2ⁿ
w_sim = 3 (NumPy tensordot: input, output, transposed copy);  w_sim = 4 (PennyLane default.qubit);
3·8·2ⁿ = probs, e_diag, scratch;   n·2ⁿ = uint8 bits matrix;   g = number of gates (autograd tape)
```

Configurable ceilings: `MEM_CEILING_MB = 512` per process (enforced by `memory_estimate_mb`, raises `QubitBudgetExceeded`), `QUBIT_CAP_HARD = 14`, `QUBIT_CAP_TRAIN = 12`. A guarded exploratory scaling study may raise them with `--allow-large` (n ≤ 24, ceiling 4096 MB, single worker).


---

## 6. Detailed PPO, DDQN and VQE algorithms

### 6.1 Information availability (normative; enforced by tests)

`✔` = may be an input; `✖` = MUST NOT be an input to the policy/decision at that point; `R` = may be used by the *environment* to compute a reward or a metric (privileged, training/evaluation only).

| Quantity | PPO obs | DDQN obs | VQE/optimiser | Reward (train) | Online feedback reward | Metrics |
|---|---|---|---|---|---|---|
| Monitor estimates (f̂, queue estimate, σ) | ✔ | ✔ (device noise estimate) | ✖ | R | ✔ | ✔ |
| True backend state (true fidelity, hidden external backlog) | ✖ | ✖ | ✖ | R | ✖ | ✔ |
| Queue/job features, prices | ✔ | ✖ | ✖ | R | ✔ | ✔ |
| Realised execution outcomes (cost, latency, violation, realised fidelity) | via EMA features only | ✖ | ✖ | R | ✔ | ✔ |
| Hamiltonian/QUBO coefficients, analytic bounds `e_lb,e_ub` | ✖ | ✔ | ✔ | R | ✔ | ✔ |
| **Shot-estimated** energy, feasible-sample fraction | telemetry EMA | ✔ (`shots_state`) | ✔ | R | ✔ | ✔ |
| **Exact** probabilities / exact `p_feas` / exact `e_min` (statevector) | ✖ | ✖ | ✔ (ideal-sim objective only) | R | ✖ | ✔ |
| Greedy baseline objective on the same instance | ✖ | ✔ (cheap, deployable) | ✖ | R | ✔ | ✔ |
| Oracle optimum (brute force / CP-SAT) | ✖ | ✖ | ✖ | R (`R_priv` only) | ✖ | ✔ |
| Surrogate predictions | ✖ (never an observation) | ✖ | ✖ | env-side outcome generation (Mode S) | ✖ | ✖ (never reported as quantum evidence) |

Consequences: (1) DDQN observations and the deployable reward use **shot estimates** (`shots_state = 256`), not exact statevector quantities, even though the simulator could provide them; exact quantities exist only for the optimiser's *ideal-simulation* objective and for metrics. (2) Anything computed from an oracle is evaluation-only or privileged-reward-only. (3) Observation builders accept only an `ObservableState` object (§14.9); a unit test builds observations from two simulator states differing only in hidden/oracle fields and asserts identical vectors.

### 6.2 PPO orchestration agent

**Observation (`OBS_DIM_PPO = 64`, float32, built by `ppo_observation(ObservableState, FeedbackMask)`):**

| Slots | Block | Content (all normalised to ≈ [0,1] or [−1,1]) |
|---|---|---|
| 0–39 | 4 backend slots × 10 | `free_slots_frac, f̂_ref (est. fidelity of a depth-100 reference circuit), σ_f, available, queue_wait_est/20, σ_queue/20, price·mult/price_ref/4, reference-job exec time/ref, energy/ref, provisioned` (absent backend → zeros) |
| 40–47 | Workload (8) | `queue_len/16, mean n_qubits/24, mean slack/60, mean budget/budget_ref, mean f_min, mean priority/3, arrival-rate EMA/λ_ref, urgent fraction (slack < 5 ticks)` |
| 48–53 | Context (6) | `t/T, price-trend EMA, backlog age/30, SLA-violation EMA, utilisation EMA, deferral-rate EMA` |
| 54–59 | Solver telemetry (6) | `fallback-rate EMA, p_alloc_feas (shot-estimated) EMA, modelled opt-latency EMA/T_ref, gap-vs-greedy EMA (clip ±1), last route, last budget level/2` |
| 60–63 | Reserved | zeros (kept so later features do not change `OBS_DIM`) |

`FeedbackMask` (used by system S7 and the `no_feedback` ablation) replaces monitor channels (`f̂, σ_f, queue estimates`) by nominal catalogue values and zeroes the outcome-derived EMAs (SLA, utilisation, deferral) and the telemetry block. S7 policies are **trained and evaluated** under the mask.

**Action space:** `MultiDiscrete([3, 4, 3, 3, 2])` = `(a_prov, a_preset, a_policy, a_budget, a_route)`; every combination is legal (no masking needed in SB3-core PPO).

| Component | Values |
|---|---|
| `a_prov` | coverage multiplier `{0: 0.8, 1: 1.0, 2: 1.3}` of pending demand slots |
| `a_preset` | objective weights `{0: cost_first, 1: fidelity_first, 2: latency_first, 3: balanced}` (§7.5) |
| `a_policy` | window ordering `{0: FCFS, 1: EDF, 2: priority-then-EDF}` |
| `a_budget` | solver budget level `{0,1,2}` (§14.8) |
| `a_route` | `{0: classical (CP-SAT), 1: quantum_first (VQE with fallback)}` |

*Provisioning rule (deterministic, documented in code):* demand slots `D = min(8, Σ q_i over queued jobs that have ≥ 1 compatible backend)`. Sort available backends by ascending `price_per_s·price_mult`. Activate backends in that order until `Σ slots ≥ mult·D`; always activate at least one backend that can serve some queued job. Provisioning cost accrues every tick for every active backend.

**Reward:** §5.5 (joint, signed profit, single SLA penalty). **Episode:** `horizon_ticks = 120`. **Algorithm:** SB3 `PPO("MlpPolicy")`, CPU, `net_arch = {pi:[128,128], vf:[128,128]}`, `n_steps=512, batch_size=128, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, learning_rate=3e-4`, 8 parallel `DummyVecEnv` copies for the baseline (single process), `total_timesteps` by profile (smoke 2k, standard 100k *(measure)*, full 300k *(measure)*). Hyper-parameters are tuned **only** on validation scenarios. Checkpoints every 10k steps; the selected checkpoint is the best on the validation set by mean joint reward (ties → lowest SLA-violation rate), chosen **before** the test set is unlocked.

### 6.3 DDQN circuit controller

**State (`STATE_DIM_DDQN = 48`, `float32`)** — all fields observable at deployment:

| Slots | Block | Fields |
|---|---|---|
| 0–15 | Hamiltonian (16) | `n/14, N/4, mean options per job/4, density of nonzero J, mean|h|/s, std|h|/s, mean|J|/s, max|J|/s, (A/c_max)/20, (B/c_max)/20, std(cost)/mean(cost) (clip 3)/3, capacity tightness Σq/Σcap (clip 2)/2, slack_bits/8, defer flag, (e_ub−e_lb)/(N·c_max) clip /10, λ̂_design (predicted circuit fidelity of the *current* spec on the optimiser device)`; `s = max(max|h|, max|J|)` |
| 16–25 | Circuit (10) | `len(ops)/K, n_params/K, depth/K, n_2q/K, steps_left/K, init one-hot (zero,H,onehot), init_chosen, edges_used/|allowed_edges|` |
| 26–30 | Gate histogram (5) | counts of `RX,RY,RZ,CNOT,CZ` / K |
| 31–40 | Shot-estimated results (10) | `ê_est, ê_best_est, Δê_last, p_alloc_feas_est, p_alloc_feas_best, empirical entropy/n, (g−q_best)/(N·c_max) (improvement over greedy, 0 if no feasible yet), shots_used_frac, evals_used/max_evals, time_used/time_limit` |
| 41–47 | Device (7) | `topology one-hot (4), p2q·100, p1q·1000, edge density of (device ∩ interaction graph)` |

`ê(E) = (E − e_lb)/(e_ub − e_lb + 1e-12)` with **analytic** bounds only. `K = K_MAX_GATES = 24`.

**Legal actions:** the 256-slot table of §14.7 with the mask rules there (init first; gates until `max_gates`; entanglers only on `interaction graph ∩ device edges`; no immediate duplicate entangler; `STOP` only once `n_params ≥ 1`).

**Environment step (`AnsatzDesignEnv.step(a)`):** apply the action; if it added a parametrised gate, run `ev_step = 6` COBYLA evaluations warm-started from the previous θ with the new parameter initialised to 0 (identity); draw `shots_state` samples from the resulting probabilities to compute shot estimates; update the state; add the evaluations to the budget counter (each sampling pass also counts as one evaluation). Episode ends on `STOP`, on `max_gates`, or when the evaluation budget `construction_cap = 0.5·max_evals` is spent; the remaining evaluations belong to the final VQE refinement.

**Deployable reward `R_obs` (difference form, so returns telescope to final quality minus resource use):**

```
r_k = w1·(ê_best,k−1 − ê_best,k)                  + w2·(p_feas,k − p_feas,k−1)
    + w3·(q̂_k − q̂_k−1)                            − w4·Δdepth_k/K − w5·Δn2q_k/K − w6·Δevals_k/max_evals
terminal (at STOP / cap):  + w_T·q̂_final·1[a feasible sampled candidate exists]  −  w_F·1[no feasible sampled candidate]
q̂_k = clip((obj_greedy − obj_best_feasible_k)/(N·c_max), −1, 1)  (0 until a feasible candidate has been sampled)
```

Default weights `w = (1.0, 0.5, 1.0, 0.2, 0.4, 0.2)`, `w_T = 2.0`, `w_F = 1.0` (tuned on validation instances only). `ê_best,k` and `p_feas,k` are **shot estimates**; `obj_greedy` is the deployable greedy solution.

**Privileged reward `R_priv` (ablation, offline only):** replace `q̂` by `q̂_priv = clip((obj_best_feasible − obj_oracle)/(N·c_max), 0, 1)` with opposite sign (reward = −gap). Any model trained with `R_priv` MUST be flagged `privileged_reward=true` in its manifest and MUST NOT be used for online/continual updates.

**Network and learning:** MLP `48 → 128 → 128 → 256` (dueling optional), Double-DQN target `y = r + γ(1−d)·Q_tgt(s', argmax_a Q_onl(s',a))` over masked actions, Huber loss, Adam `lr=1e-3`, `γ=0.98`, replay 50k, batch 64, hard target sync every 500 gradient steps, ε-greedy over *legal* actions (1.0 → 0.05 linearly over 40% of episodes), gradient clip 10. Curriculum: stage 1 `n ∈ {6,8}`, stage 2 `n ≤ 10`, stage 3 `n ≤ 12`; advance when the validation mean `norm_gap` has not improved for 200 episodes. **Domain randomisation of the optimiser device** during training: topology ∈ {all_to_all, line, ring, grid}, `p2q ∈ {0, 1e-3, 5e-3, 2e-2}`. Held out for OOD tests: topology `heavy_hex_like`, `p2q = 5e-2`.

### 6.4 VQE algorithm (ideal-statevector mode and shot mode)

```
INPUT  qp (QuboProblem), spec (AnsatzSpec), engine, cfg (VQEConfig), rng, θ0 (optional)
1  e_diag ← qp.energies(); init ← initial_state(spec, qp)
2  θ ← θ0 or init_theta(cfg); best ← +∞; evals ← 0
3  define f(θ): p ← engine.probs(spec, θ, init); evals += 1
              E ← p·e_diag                               (mode "ideal": analytic)
              E ← mean(e_diag[sample(p, shots_in_loop)])  (mode "shot": finite-shot estimate)
              track best (E, θ); append best-so-far to energy_trace
4  optimise f with COBYLA(rhobeg=0.5) | Adam (PennyLane/torch backprop, ideal mode only) | SPSA
   stop on: evals ≥ max_evals | wall ≥ time_limit | no best-improvement > tol for `patience` evals
5  p* ← engine.probs(spec, θ_best, init); samples ← rng.choice(2ⁿ, size=shots_final, p=p*)
6  cands ← rank_candidates(samples, qp, top_k=64); q ← best_feasible(cands)
7  report E, p_alloc_feas, p_qubo_consistent, q (if any), norm_gap (evaluation), evals, depth, n_2q, times
```

Shot noise enters the optimisation only in `shot` mode and always at the final sampling step. The default benchmark mode is `ideal` for the optimiser objective (documented simplification), with a `shot`-mode sensitivity experiment (§16.5).

### 6.5 RAQO decision round (normative pseudo-code)

```
function raqo_round(sim, ppo, ddqn, cfg, rng):
    obs ← ppo_observation(sim.observable_state(), feedback_mask)
    a   ← ppo.predict(obs)                        # (prov, preset, policy, budget, route)
    sim.apply_provisioning(provisioning_rule(a.prov, sim.observable_state()))
    inst, outside ← build_instance(sim.queue(), sim.backend_states(), sim.now, preset(a.preset),
                                   policy(a.policy), qubit_cap=cfg.qubit_cap_hard)
    if inst is None: sim.advance(); return
    sol ← solve_round(inst, route(a.route), budget_level=a.budget, cfg, controller=ddqn, rng)   # §10.3
    sim.execute(assignments_from(sol.allocation), dispatch_delay=sol.modelled_latency_ticks)
    summary ← sim.advance()
    log(sol, summary, reward(summary, sol))         # → experience store, MLflow, surrogate recalibration pool
```

### 6.6 Agent interaction, coupling and training order

* **PPO → DDQN/VQE:** PPO's `a_budget` sets `max_evals`, `max_gates`, `shots_final`, `time_limit_s`; `a_route` can bypass layers B/C entirely; `a_preset` changes the QUBO coefficients (hence the DDQN's state).
* **DDQN/VQE → PPO:** only through telemetry (shot-estimated feasibility, gap vs greedy, modelled latency, fallback rate).
* **Non-stationarity management:** (1) train DDQN first on the Track-A instance generator with domain randomisation; (2) freeze DDQN and train PPO (Mode R or S, §15.3); (3) optional alternating fine-tuning (≤ 2 cycles) with the other agent frozen and a fresh validation check each cycle; joint end-to-end gradient training is explicitly out of scope.
* **Retraining triggers (deployment loop, S6):** rolling SLA-violation rate above the validation 95th percentile for 20 ticks, or surrogate drift flag (§15.4), or calibration-epoch change → schedule retraining; retraining MUST re-run the validation gate before a new checkpoint replaces the old one.


---

## 7. QaaS simulator and backend model

All numbers in this chapter are **synthetic defaults** (provenance `synthetic`, see §8.1). The simulator is a discrete-time engine: **1 tick = 60 simulated seconds**, episode horizon 120 ticks.

### 7.1 Entities

`Job` (immutable), `BackendSpec` (static), `BackendState` (dynamic, includes hidden truth and monitor estimates), `ScenarioTrace` (pre-generated exogenous events), `QaaSSimulator` (engine). Types in §14.2.

### 7.2 Default backend catalogue (`configs/backends/catalog_default.yaml`)

| name | kind | N qubits | slots Q_j | topology | native 2q | p1q | p2q | p_ro | max depth | t_shot (s) | price/s | energy/s | op cost/s | prov cost/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `qpu_hifi` | qpu | 16 | 1 | grid | cz | 1e-4 | 2e-3 | 1.5e-2 | 300 | 0.010 | 1.60 | 0.80 | 0.50 | 3.0 |
| `qpu_mid` | qpu | 27 | 2 | heavy_hex_like | ecr | 3e-4 | 6e-3 | 2.5e-2 | 400 | 0.007 | 0.90 | 0.80 | 0.30 | 2.0 |
| `sim_cloud` | sim | 26 | 3 | all_to_all | – | 0 | 0 | 0 | none | 0.030 | 0.25 | 0.30 | 0.10 | 1.0 |
| `hpc_classical` | classical | 12 | 3 | all_to_all | – | 0 | 0 | 0 | none | 0.060 | 0.10 | 0.20 | 0.05 | 0.5 |

Capacity unit (explicit, per the research report's caution): **concurrent job slots per decision round**, `q_i = 1` for every job. Qubit compatibility is a separate hard check. `sim_cloud` is a noise-free statevector-style service (shot noise only); `hpc_classical` runs only classically-emulable jobs.

### 7.3 Workload generator and scenario families

Job mix defaults (all parameters in `configs/scenarios/*.yaml`): `n_qubits` ∈ {2..10} (weights decreasing), 10% in 11..20; `depth` ~ LogNormal clipped to [10, 300]; two-qubit fraction `f2q ~ U(0.2, 0.5)` giving `n_2q = round(f2q·depth·n/2)` and `n_1q = depth·n − 2·n_2q`; `shots` log-uniform on [2000, 20000]; deadline slack `~ LogNormal(median 20 ticks, σ 0.6)` clipped to [4, 80]; `budget = (1 + U(0.2, 1.5)) × expected cost on the median-priced compatible backend`; `min_fidelity ~ clip(N(0.65, 0.12), 0.5, 0.92)`; `priority ~ {1: 0.5, 2: 0.3, 3: 0.2}`; `classical_ok` with probability 0.3 if `n ≤ 8`.

| Family | Mechanism |
|---|---|
| `steady` | constant `λ_base`, calibrated by `calibrate_arrival_rate` so the FCFS utilisation of provisioned backends is ≈ 0.7 *(measure)* |
| `burst` | arrival rate ×3 for a window of ticks (start/length drawn per config) |
| `degradation` | permanent error-rate multiplier on one QPU from a drawn tick; plus calibration-drift acceleration |
| `outage` | one backend unavailable for a drawn interval (scheduled) or Markov MTBF/MTTR |
| `price_shock` | price multiplier ×(1.5–3) on a backend subset over a drawn interval |
| `mixed` | 30% tight deadlines, 20% priority-3, lognormal budgets, mild burst, drift, random outage |

Scenario *families* are fixed; scenario *configurations* (parameter draws) are what the train/validation/test splits partition (§16.1).

### 7.4 Eligibility — hard checks (before any encoding)

A pair `(i, j)` survives only if **all** hold: backend provisioned **and** available; `n_i ≤ N_j`; `depth_i ≤ max_depth_j` (if defined); `kind ≠ classical or (classical_ok and n_i ≤ 12)`; expected `client_cost ≤ budget_i`; and the chance constraints of §5.2 (`p_late, p_fid, p_budget ≤ τ`). Infeasible pairs are removed, not penalised. Up to `MAX_ELIGIBLE_PER_JOB = 3` pairs with the lowest `raw_cost` are kept (a documented pruning heuristic; the pruning rate is logged).

### 7.5 Objective presets (`configs/objective_presets.yaml`)

| preset | α (cost) | β (latency) | γ (energy) | δ (quality) | ε (SLA risk `p_viol`) | η (profit) | ζ (consolidation) | τ_fid |
|---|---|---|---|---|---|---|---|---|
| `cost_first` | 0.45 | 0.10 | 0.05 | 0.10 | 0.15 | 0.10 | 0.05 | 0.25 |
| `fidelity_first` | 0.10 | 0.10 | 0.05 | 0.50 | 0.15 | 0.05 | 0.05 | 0.10 |
| `latency_first` | 0.10 | 0.50 | 0.05 | 0.10 | 0.15 | 0.05 | 0.05 | 0.25 |
| `balanced` | 0.25 | 0.20 | 0.05 | 0.20 | 0.20 | 0.05 | 0.05 | 0.25 |

Ablation `no_sla_terms`: ε = 0, `V_t` weight `w_s = 0` and chance constraints disabled.

### 7.6 Time model: simulated latency versus laptop wall-clock

* **Laptop wall-clock** (measured): used only for overhead analysis (§16.9) and calibration.
* **Modelled optimiser latency** (used *inside* simulated time): `opt_latency_s = n_evals · t_eval_model`, `t_eval_model = shots_per_eval · t_shot_opt + t_overhead_opt` with defaults `shots_per_eval = 1024, t_shot_opt = 0.0005 s, t_overhead_opt = 0.3 s` (≈ 0.81 s/evaluation; synthetic). Dispatch starts at `now + opt_latency_s/60` ticks. CP-SAT latency is its measured CPU time (negligible).
* This makes budget levels economically meaningful (level 2 ≈ 300 evaluations ≈ 4 ticks of delay) without reading laptop speed as quantum-hardware speed. The three constants are sensitivity-tested (×0.25, ×1, ×4).

### 7.7 SLA, deferral and expiry (single definition)

* A job is **SLA-compliant** iff it completes by `deadline_tick`, its realised fidelity is ≥ `min_fidelity`, and its realised client cost is ≤ `budget`.
* **Deferral** (the DEFER option) leaves the job in the queue and raises its defer cost; it is not a violation until expiry.
* **Expiry:** a queued job expires at the first tick where even an idle compatible backend could not finish it by its deadline; it is a violation, with no revenue and no refund.
* There is **no permanent "deny" action** in the baseline (admission control is therefore implicit through deferral/expiry). Deferral rate, expiry rate and queue age are reported so rejection-like behaviour is visible.
* Predicted vs realised compliance are distinct logged fields: `sla_pred = 1 − p_viol` at dispatch, `sla_real ∈ {0,1}` at completion.

### 7.8 Paired traces and common random numbers

`traces.py` pre-generates, per `(scenario configuration, seed)`: arrival list (full `Job` objects), outage schedule, price path, external-load arrivals per backend, drift innovations, and a per-`(job_id, backend)` seed for execution noise. All systems under comparison replay the same trace; only decisions differ. Traces are written to `data/traces/{split}/{family}_{config_id}_{seed}.json` with a content hash.


---

## 8. Noise model

### 8.1 Provenance policy

Every noise-related parameter in YAML carries `provenance: synthetic | literature_derived | measured`. **All defaults are `synthetic`.** Changing a label to `literature_derived` or `measured` requires an ADR citing the source. Papers, figures and dashboards MUST say "synthetic noise parameters" unless the label says otherwise; no output may describe them as hardware measurements.

### 8.2 Execution-noise model for jobs (layer: simulator)

Per backend: single-qubit error `p1q`, two-qubit error `p2q`, readout error `p_ro`, native two-qubit gate, topology, `max_depth`.

```
routing overhead:   ρ_j = 1 + κ_r · (1 − d_j) · (n_i / N_j),      d_j = |E_j| / C(N_j, 2),  κ_r = 1.5      (a simplification, not transpilation)
gate-set factor:    κ_g = 1.0 (native cz/ecr/cx) | 1.5 (if decomposition is needed)             (synthetic)
circuit fidelity:   f_ij = (1 − p1q)^{n_1q} · (1 − p2q)^{κ_g·ρ_j·n_2q} · (1 − p_ro)^{n_i} · D_j(depth)
depth limit:        D_j(depth) = 1 if depth ≤ max_depth_j else job ineligible
```

*Drift:* true log-error-rates follow an Ornstein–Uhlenbeck process `d ln p = −θ(ln p − ln p̄)dt + σ dW` plus an upward sawtooth between recalibration events every `recal_period` ticks (default 60) that reset the process to `p̄`; scenario `degradation` multiplies `p̄` from a start tick. *Monitor:* observed error rates are the true rates with log-normal noise (σ_mon = 0.05) and a one-tick lag; the monitor's own uncertainty σ feeds `σ_f` (§5.2). *Queue uncertainty:* hidden external backlog (Poisson external jobs, log-normal durations) is invisible; the monitor reports `wait_est = wait_true·(1 + N(0, σ_q=0.15))` with a one-tick lag; true execution time is multiplied by `τ ~ LogNormal(0, 0.15)`. *Outage:* scheduled intervals and/or a two-state Markov chain (MTBF, MTTR in ticks). *Price:* scheduled multipliers times AR(1) noise (ρ=0.9, σ=0.03). *Shot noise on realised fidelity:* observed fidelity `~ Binomial(shots, f)/shots` (σ = √(f(1−f)/shots)); the realised value used for SLA is the **true** `f` perturbed by this shot noise.

### 8.3 Optimiser-device noise (layer: VQE/QAOA simulation)

The VQE device is described by `OptimizerDeviceSpec(topology, p1q, p2q, p_ro, native_2q)` and has three fidelity levels:

| Level | Model | Use | Cost |
|---|---|---|---|
| 0 | Ideal statevector | default; unit tests; most experiments | `O(2ⁿ·g)` |
| 1 | `λ = (1−p1q)^{N1q}(1−p2q)^{N2q}`; `p' = R^{⊗n}[ λ·p + (1−λ)/2ⁿ ]` with symmetric readout-flip matrix `R = [[1−p_ro, p_ro],[p_ro, 1−p_ro]]` applied per qubit | noise-adaptivity and noise-sensitivity experiments | `+O(n·2ⁿ)` |
| 2 | Per-gate depolarising channel on a density matrix (`4ⁿ`), `n ≤ 8` only | **validation of Level 1 only** (measures its approximation error); never used for training or main results | `O(4ⁿ·g)` |

`N1q, N2q` are the *circuit's* gate counts: ansatz gates, the `onehot_w` initialisation (its two-qubit cost `Σ_g (m_g − 1)`), and — for QAOA — the cost-layer decomposition (§14.7). Limitation, stated in the paper: a global depolarising channel flattens all structure uniformly and cannot capture coherent errors, crosstalk or gate-dependent noise, so **rankings of ansatzes under Level 1 need not match real devices**. The Level-1 vs Level-2 discrepancy (total-variation distance of probabilities and difference in `p_alloc_feas`) is reported (Gate 5 and §16.6).

### 8.4 Simplified versus derived — declaration table (to be copied into `docs/THREATS_TO_VALIDITY.md`)

| Component | Status |
|---|---|
| Error-rate magnitudes, drift parameters, price and queue processes | synthetic |
| Fidelity = product of per-gate survival | standard first-order approximation, simplified |
| Routing overhead ρ_j | heuristic proxy for transpilation |
| Global depolarising + readout (Level 1) | simplified; validated against Level 2 on n ≤ 8 only |
| Shot noise | derived (binomial) |
| Gate-set factor κ_g | synthetic |
| Nothing in the model is measured from vendor hardware | — |


---

## 9. QUBO and Ising implementation

Design review **R1** (§19) MUST be completed and signed off before any code in this chapter is written. Conventions (§14.1): MSB-first variable ordering, `x = (1 − Z)/2`, float64.


### 9.1 `quantum/qubo.py` — QUBO builder and penalty rules

**Variables and ordering.** For job `i = 0..N_w−1` in window order, one variable per pruned option `o = 0..|E_i|−1`, then (if `allow_defer`) one DEFER variable. Jobs occupy **contiguous** variable ranges (a *job group*). Slack variables (only for backends whose capacity is slack-encoded) follow, ordered by backend then bit.

```python
@dataclass(frozen=True)
class VarRef:
    kind: Literal["x", "slack"]
    job: int | None; opt: int | None      # for kind == "x": opt == DEFER (-1) for the defer variable
    backend: int | None; bit: int | None  # for kind == "slack"

@dataclass
class QuboProblem:
    n: int
    Q: np.ndarray                 # (n, n) float64, upper-triangular INCLUDING diagonal; diag = linear terms (x_k^2 = x_k)
    offset: float                 # constant so that E(x) = x^T Q x + offset
    var_index: list[VarRef]       # len n
    job_groups: list[list[int]]   # variable indices per job (x-variables only)
    cost_vec: np.ndarray          # (n,) shifted non-negative economic cost per variable (0 for slack)
    cost_offset: float            # sum of per-job shifts => raw objective = cost_vec·x + cost_offset (for one-hot states)
    c_max: float                  # max(cost_vec) (>= 1e-6 enforced)
    penalties: dict               # {"A": float, "B": float, "kappa_A":..., "kappa_B":..., "capacity_mode_by_backend": {...}}
    e_lb: float; e_ub: float      # analytic bounds (below)
    instance: AllocationInstance

    def energies(self) -> np.ndarray: ...        # (2**n,) float64 via bits_matrix; cached
    def feasible_mask(self) -> np.ndarray: ...   # (2**n,) bool; allocation-level feasibility, slack bits ignored; cached
    def consistent_mask(self) -> np.ndarray: ... # (2**n,) bool; feasible AND slack bits equal the exact unused capacity (no penalty residue); cached
    def decode(self, bits: np.ndarray) -> Allocation: ...        # bits (n,) uint8 -> Allocation (feasible flag set via check_allocation)
    def objective_vector(self) -> np.ndarray: ...# (2**n,) raw objective for feasible states, +inf for infeasible

class QuboBuilder:
    def __init__(self, penalty_cfg: PenaltyConfig, qubit_cap: int): ...
    def build(self, inst: AllocationInstance) -> QuboProblem:   # raises QubitBudgetExceeded(n, cap) if n > qubit_cap
def bits_matrix(n: int) -> np.ndarray: ...       # (2**n, n) uint8, MSB-first (see §4.1)
def add_squared_linear(Q, offset, idx: list[int], w: list[float], target: float, coeff: float) -> float:
    """Adds coeff * (sum_k w_k x_k - target)^2 into Q (upper-tri) and returns the new offset."""
```

**Energy.** `E(x) = xᵀ Q x + offset`.

**Terms (all added into `Q`/`offset`):**

1. *Economic:* `Q[k,k] += cost_vec[k]` for every x-variable, where costs are shifted **per job group**: `cost_vec[k] = raw[k] − s_i`, `s_i = min over group i of raw` (options and DEFER), so `cost_vec ≥ 0` and `cost_offset = Σ_i s_i`. Because exactly one variable per job is 1 in feasible states, the shift is a constant and does not change the feasible optimum.
2. *Assignment (one-hot) penalty (DEFER is a member of the group):* `A · Σ_i (1 − Σ_{k∈G_i} x_k)²`. Expanded (using `x² = x`): for each group `G`, `Q[k,k] += −A` ∀k∈G, `Q[k,l] += 2A` ∀k<l∈G, `offset += A`.
3. *Capacity, pairwise mode* (default when `capacity_pairwise_is_exact`): for every local backend `j` and every pair of jobs `i<i'` both having an option on `j` with `q_i + q_i' > Q_j`: `Q[k_ij, k_i'j] += B`.
4. *Capacity, slack mode* (only for backends where pairwise is not exact): slack bits `L_j = ceil(log2(Q_j + 1))`, weights `2^b`; add `B · (Σ_i q_i x_ij + Σ_b 2^b s_jb − Q_j)²` using `add_squared_linear`. The expansion is: diagonal `B(w_k² − 2 Q_j w_k)`, off-diagonal `2B w_k w_l`, offset `+B Q_j²`.
5. *Global budget:* **not** encoded by default (`global_budget_mode = "decoder"`): it is checked as a hard constraint in feasibility/decoding. (Encoding it needs slack bits for a continuous quantity; that is a documented future option, `kappa_C` reserved.)

**Penalty coefficient formulas (single source of truth):**

```
c_max = max(cost_vec),  if c_max < 1e-6 then c_max = 1.0
A = kappa_A * c_max            (default kappa_A = 2.0)
B = kappa_B * c_max            (default kappa_B = 2.0)
```

*Guarantee and its limits:* see the Lemma and proof sketch in §5.6. In pairwise-capacity mode the penalty rule preserves the feasible optimum (assuming `allow_defer`); slack-encoded capacity is **not** covered by the lemma and MUST be verified by brute force (Gate 3). Without DEFER no guarantee exists (the instance may be infeasible).

**Offline-only penalty tuning** (never in the online loop — it needs an oracle):

```python
def tune_penalties(inst, builder_cfg, kappa0=2.0, growth=1.5, kappa_max=16.0) -> tuple[QuboProblem, dict]:
    """Loop: build QUBO -> brute-force argmin of energies() -> accept iff the argmin state is feasible AND its raw objective
    equals the oracle objective (brute_force_oracle) within 1e-9; else kappa *= growth. Returns (qp, report) where
    report = {"kappa": float, "tuned": bool, "iterations": int, "ratio_to_cmax": float}. If kappa exceeds kappa_max, tuned=False."""
def brute_force_oracle(qp: QuboProblem) -> tuple[np.ndarray, float, float]:  # (best_bits, best_raw_objective, e_min_over_all_states)
```

**Analytic energy bounds (used for normalisation inside agent states/rewards; no oracle):**
`e_lb = offset + Σ_k min(0,Q_kk) + Σ_{k<l} min(0,Q_kl)`, `e_ub = offset + Σ_k max(0,Q_kk) + Σ_{k<l} max(0,Q_kl)`. Normalised energy `ê(E) = (E − e_lb)/(e_ub − e_lb + 1e-12) ∈ [0,1]`.


### 9.2 `quantum/ising.py` — Ising mapping (sign convention `x = (1 − Z)/2`)

```python
@dataclass
class IsingProblem:
    n: int
    h: np.ndarray        # (n,) float64   coefficient of Z_k
    J: np.ndarray        # (n, n) float64 strictly upper-triangular, coefficient of Z_k Z_l
    offset: float        # coefficient of identity
    scale: float         # normalisation factor (>= 1e-12); exported hardware-style coefficients are h/scale, J/scale

def qubo_to_ising(qp: QuboProblem) -> IsingProblem: ...
def ising_energies(ip: IsingProblem) -> np.ndarray: ...   # (2**n,) float64, evaluates with z = 1 - 2x
def pauli_terms(ip: IsingProblem) -> tuple[list[float], list[list[int]]]: ...  # coefficients and wire lists for qml.Hamiltonian export
```

**Derivation (must be implemented exactly).** Write `E = Σ_k a_k x_k + Σ_{k<l} b_kl x_k x_l + c₀` with `a_k = Q[k,k]`, `b_kl = Q[k,l]`, `c₀ = offset`. Substitute `x = (1 − z)/2`:
- linear: `a_k x_k = a_k/2 − (a_k/2) z_k`
- pair: `b_kl x_k x_l = (b_kl/4)(1 − z_k − z_l + z_k z_l)`

```
h_k          = − a_k/2 − (1/4) Σ_{l ≠ k} b_{kl}          (b symmetric in the sum: b_{kl} = b_{lk} = Q[min,max])
J_kl         = b_kl / 4                                  (k < l)
offset_ising = c₀ + Σ_k a_k/2 + Σ_{k<l} b_kl/4
```

**Golden test vector (must pass):** `n=2`, `Q=[[1,2],[0,−1]]`, `offset=0.5` → QUBO energies for `x=(0,0),(0,1),(1,0),(1,1)` are `0.5, −0.5, 1.5, 2.5`; Ising: `h=(−1.0, 0.0)`, `J₀₁=0.5`, `offset=1.0`, and `ising_energies` must return the same four numbers (with `z = 1−2x`). Additionally `ising_energies(qubo_to_ising(qp)) == qp.energies()` within `1e-9` for every state of 200 random instances.



### 9.3 Golden tests (hand-derived; must pass bit-for-bit within 1e-12)

**G-A (assignment term).** One job, three variables (options `a, b`, then DEFER) with shifted costs `cost = (0, 0.3, 0.9)`, `c_max = 0.9`, `κ_A = 2 ⇒ A = 1.8`. Then `Q_kk = cost_k − A = (−1.8, −1.5, −0.9)`, `Q_kl = 2A = 3.6` for every pair, `offset = A = 1.8`. Expected energies: `(1,0,0)=0.0`, `(0,1,0)=0.3`, `(0,0,1)=0.9`, `(0,0,0)=1.8`, `(1,1,0)=2.1`, `(1,1,1)=8.4`. (Check: `(1,1,1)`: cost 1.2 + `A(1−3)² = 7.2`.)

**G-B (pairwise capacity).** Two jobs, each with one option on the same backend (`Q_j = 1`, `q = 1`) plus DEFER. Variables `(x0: job0→b, x1: job0 DEFER, x2: job1→b, x3: job1 DEFER)`; shifted costs `(0, 0.3, 0, 0.3)`, `c_max = 0.3`, `κ = 2 ⇒ A = B = 0.6`. Expected: both on `b` `(1,0,1,0)` → `0.6` (all from `B`); one deferred `(1,0,0,1)` and `(0,1,1,0)` → `0.3`; both deferred `(0,1,0,1)` → `0.6`; the unique feasible minimum value is `0.3` and every minimiser is feasible.

**G-C (Ising):** the `n = 2` vector of §9.2.

**G-D (slack capacity).** One backend with `Q_j = 3`, **four** jobs each with one option on it (`q = 1`; three jobs would make the constraint non-binding) plus a DEFER variable per job, slack bits `L = 2` (weights 1, 2): `n = 4 + 4 + 2 = 10`. Exhaustively verify over all `2^10` states that the slack-capacity penalty `B(Σ_i x_i + s − 3)²` is zero **iff** `Σ_i x_i ≤ 3` and `s = 3 − Σ_i x_i`, and that `capacity_pairwise_is_exact` returns `False` for this instance (every pair fits, the four-job set does not).

### 9.4 Mandatory verification suite (maps to the reviewer's checks B and C)

| Check | Test |
|---|---|
| Every QUBO coefficient and offset | `test_qubo_coefficients_match_reference`: an independent, deliberately naive implementation (explicit Python loops over variables and constraints, expanding squares with `sympy`-free arithmetic) must equal `QuboBuilder` output on 200 random instances; `max|Q − Q_ref| < 1e-12`, `|offset − offset_ref| < 1e-12` |
| One-hot constraints | for all `2ⁿ` states of 200 random tiny instances: `assignment penalty == A·Σ_i (1 − Σ_{k∈G_i} x_k)²` computed independently |
| Capacity penalties (pairwise) | energy contribution equals `B·#conflicting selected pairs`; no contribution from non-violating pairs |
| Binary slack encoding | G-D plus random capacities `Q_j ∈ {1..7}`: unused-capacity representability and zero-penalty ⇔ exact slack |
| Feasibility decoder | `decode(bits)` agrees with `check_allocation` on all states of 200 instances; `feasible_mask`, `consistent_mask` agree with independent loops |
| Exact tiny-instance solutions | for 500 random instances (n ≤ 12): `brute_force` optimum objective == CP-SAT optimum objective within 1e-9 |
| Penalty rule preserves feasible optimum | pairwise mode, `κ ∈ {1.5, 2, 4, 8}`, 500 instances: the QUBO global minimiser is feasible and its objective equals the CP-SAT optimum (Lemma, §5.6). Slack mode: same test with outcomes **recorded**, failures trigger the offline tuner and are reported (not hidden) |
| Ising sign/offset | G-C; and `ising_energies == qp.energies()` within 1e-9 for **every** basis state of 200 random instances (n ≤ 12); plus one test per sign flip (`x = (1+Z)/2` must fail it) |
| Randomised equivalence | Hypothesis-style loop (plain `numpy` generator, fixed seeds) over random `Q, offset` of size 2..12 |


---

## 10. Classical baselines and fallback

### 10.1 Scheduling baselines (operate on the same simulator, eligibility and traces)

All baselines use the **same hard eligibility rules and chance constraints** (§7.4) so that no method is advantaged by seeing infeasible pairs; they differ only in how they choose among eligible pairs. Provisioning for baselines is `FixedProvisioner(level=1)` unless stated.

| ID | Rule |
|---|---|
| `fcfs` | jobs in arrival order; each to the eligible backend with the earliest estimated completion |
| `round_robin` | cycle through eligible backends in catalogue order (skip ineligible) |
| `best_fit` | eligible backend whose free-slot count after assignment is smallest ≥ 0 (tightest fit), ties → lowest cost |
| `min_min` | repeatedly pick the (job, backend) pair with the smallest estimated completion time over all unassigned jobs |
| `greedy_window` | `heuristics.greedy` on the window instance (min `raw_cost`, capacity-aware) |
| `cpsat_window` | CP-SAT on the **same window** instance (budget-matched reference for every windowed method) |
| `cpsat_full_queue` | CP-SAT on the **whole queue** (no qubit cap, ≤ 16 jobs, ≤ 2 s) — shows the price of the 14-qubit window; never a fair opponent for VQE, always reported next to `cpsat_window` |
| `random_policy` | uniformly random PPO actions (sanity floor for learned policies) |


### 10.2 `solvers` — classical solvers

```python
# solvers/cpsat.py
@dataclass
class SolveResult:
    allocation: Allocation | None
    objective: float | None
    status: Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "TIMEOUT", "ERROR"]
    wall_time_s: float
    solver: str

def solve_cpsat(inst: AllocationInstance, time_limit_s: float = 1.0, num_workers: int = 1, seed: int = 0) -> SolveResult: ...
```

CP-SAT model: Boolean `x[i][o]` per option plus `x[i][DEFER]` if `allow_defer`; `AddExactlyOne` per job; for every local backend `j`: `Σ_i q_i·x[i][o→j] ≤ capacity[j]`; if `global_budget` set: `Σ client_cost·x ≤ global_budget` (scaled to integers ×1000); objective: minimise `Σ round(raw_cost·1e6)·x` (use `defer_cost` for DEFER). Set `solver.parameters.max_time_in_seconds`, `num_search_workers = num_workers`, `random_seed = seed`. After solve, recompute the objective as a float from the returned allocation (do not trust the scaled integer value). Status mapping: `OPTIMAL→"OPTIMAL"`, `FEASIBLE→"FEASIBLE"`, `INFEASIBLE→"INFEASIBLE"`, `UNKNOWN`/timeout→`"TIMEOUT"`, exceptions→`"ERROR"`.

```python
# solvers/heuristics.py
def greedy(inst, order: Literal["fcfs","edf","priority"] = "fcfs") -> Allocation:
    """For each job in order choose the min raw_cost option with remaining capacity, else DEFER (if allowed)."""
def local_search(inst, start: Allocation | None, rng, max_iters: int = 200) -> Allocation:
    """Best-improvement hill climb over single-job re-assignments and pair swaps; only accepts feasible moves."""
def random_sampling(inst, n_samples: int, rng) -> Allocation:
    """Draw uniformly random per-job choices (options + DEFER); keep the best feasible; DEFER-all if none feasible."""
def brute_force(qp: QuboProblem) -> tuple[Allocation, float]:   # exact, via objective_vector(); n <= 14 only
```

Baseline sample sizes in Track A: `random_sampling_1x` uses `n_samples = shots_final` (same number of candidate allocations that the quantum method decodes); `random_sampling_10x` uses `10 × shots_final` as a stronger baseline.



Additional Track-A solver baselines: `qaoa_p{1,2,3}` (§14.8, with gate accounting), `vqe_fixed_hea_L{2,3}`, `vqe_fixed_hea_onehot_L{2,3}` (feasible-subspace init), `vqe_ddqn` (and `vqe_ddqn_onehot_only`, `vqe_ddqn_no_mask`, `vqe_ddqn_no_feas_reward` ablations), `qaoa_xy_p{1,2}` (optional constraint-preserving mixer). All VQE-family methods get the same budget level (`max_evals` counts **all** circuit evaluations, incl. DDQN construction).

### 10.3 `solve_round` and CP-SAT fallback triggers (exact rules)

```python
class FallbackReason(str, Enum):
    NONE = "none"
    PPO_CLASSICAL_ONLY = "ppo_classical_only"     # routing decision, not a failure
    QUBIT_CAP = "qubit_cap_exceeded"
    NO_FEASIBLE_CANDIDATE = "no_feasible_candidate"
    VQE_TIMEOUT = "vqe_timeout"
    VQE_EXCEPTION = "vqe_exception"
    QUALITY_GUARD = "quality_guard"
    SURROGATE_REJECT = "surrogate_reject"          # Mode S only: surrogate predicted/sampled an infeasible outcome
    CPSAT_FAILED_GREEDY = "cpsat_failed_use_greedy"

def solve_round(inst, route, budget_level, cfg, controller, rng, *, quality_guard_tau=None,
                benchmark_oracle=False, mode="real", surrogate=None) -> RoundSolution: ...
```

1. `route == "classical"` → CP-SAT (`time_limit_s = cfg.cpsat_time_limit_s`, default 1.0). `solver_used = "cpsat"`, reason `PPO_CLASSICAL_ONLY`.
2. `n = qubit_count(inst)`; if `n > qubit_cap_hard` or `QuboBuilder.build` raises `QubitBudgetExceeded` → CP-SAT, reason `QUBIT_CAP`. (Window planning normally prevents this; the branch exists for safety and is counted.)
3. Build QUBO (`tune = False` online; fixed κ), Ising, `e_diag`, masks.
4. `spec, construction_evals, θ0 = controller.design(...)`; run VQE with `max_evals − construction_evals`. Any exception → CP-SAT, reason `VQE_EXCEPTION`, traceback logged.
5. `cands = rank_candidates(samples, qp, 64)`; `q = best_feasible(cands)`. Record `p_alloc_feas`, `p_qubo_consistent`, `quantum_candidate_feasible`, `quantum_candidate_objective` **before any merge** (these feed solver-quality metrics).
6. If `q is None`: reason `VQE_TIMEOUT` if the run timed out else `NO_FEASIBLE_CANDIDATE`; → CP-SAT.
7. Optional quality guard (`quality_guard_tau`): if `q.objective − greedy.objective > τ·max(1, |greedy.objective|)` → greedy, reason `QUALITY_GUARD` (off by default; one benchmarked variant).
8. If CP-SAT status ∉ {OPTIMAL, FEASIBLE} → greedy, reason `CPSAT_FAILED_GREEDY`; if greedy infeasible → DEFER-all (`solver_used = "defer_all"`; feasible whenever `allow_defer`).
9. `benchmark_oracle=True` fills `oracle_objective` (brute force).
10. `modelled_latency_s` = `n_evals·t_eval_model` (VQE route, incl. any failed attempt before fallback) + measured CP-SAT time.

`mode = "surrogate"` replaces steps 3–6 by `surrogate.sample_outcome(...)` (§15.3); rows produced in that mode carry `solver_mode="surrogate"` and are **excluded** from every reported table (§17.5).

### 10.4 Orchestration systems under comparison (the seven required systems plus references)

| ID | Orchestration (layer A) | Allocation solver (layer B) | Ansatz (layer C) | Feedback |
|---|---|---|---|---|
| **S1** | `HeuristicOrchestrator` (prov 1.0, `balanced`, EDF, budget level 1) | CP-SAT on window | — | on |
| **S2** | PPO (route forced to classical) | CP-SAT on window | — | on |
| **S3** | Fixed (as S1 but route `quantum_first`, budget level 1) | VQE + CP-SAT fallback | fixed HEA (L=2, `hadamard` init) | on |
| **S4** | Fixed (as S3) | VQE + CP-SAT fallback | DDQN | on |
| **S5** | PPO (trained with S5 in the loop) | VQE + CP-SAT fallback | fixed HEA (L=2, `hadamard` init) | on |
| **S6** | PPO (trained with S6 in the loop) — **full RAQO** | VQE + CP-SAT fallback | DDQN | on |
| **S7** | PPO with `FeedbackMask`, trained and evaluated under the mask; surrogate recalibration and retraining triggers disabled | VQE + CP-SAT fallback | DDQN | **off** |
| refs | `fcfs, round_robin, best_fit, min_min, greedy_window, cpsat_window, cpsat_full_queue, random_policy` | — | — | on |
| variants | S3b/S5b with `fixed HEA + onehot_w` init; S6g with `quality_guard` | | | |

"Feedback off" removes *execution feedback to the learning/estimation loop*; the within-round shot feedback that drives DDQN construction is part of the optimiser, not execution feedback, and stays on in S7. A diagnostic S7a (policy trained *with* feedback, evaluated *without*) is reported separately to expose observation-shift effects.


---

## 11. Extension modules E1, E2, E3 (optional; configurable; start only after milestone M2)

General rules: each extension is a separate package under `src/qrapid/extensions/`, enabled via `configs/extensions/<name>.yaml` (`enabled: false` by default), imports nothing from the other extensions, and is evaluated **against the baseline with matched budgets**. The baseline must pass every gate with all three disabled. Each extension has its own design review (R7) and ADR.

### 11.1 E1 — Noise-informed, constraint-aware warm start

**Pipeline:** relaxation → feasible allocation representation → one-hot/constraint-aware state → fidelity prediction → regularisation `ε` → VQE initialisation.

1. **Relaxation (deployable, classical, cheap):** solve the LP relaxation of the window allocation with `scipy.optimize.linprog(method="highs")`: variables `c_{io} ∈ [0,1]`, `Σ_o c_io = 1` per job (DEFER included), capacity `Σ_i q_i c_io|_{backend j} ≤ Q_j`, optional global budget; objective `Σ raw_cost·c`. Alternative `solution_pool` mode: the top-K (K ≤ 8) distinct CP-SAT solutions weighted by `softmax(−obj/T)`.
2. **Allocation representation:** `c ∈ R^{N×(|E_i|+1)}`, rows on the simplex. *This is relaxed assignment feasibility only*: LP capacity feasibility holds for the fractional point but a sampled integral state need not respect capacity.
3. **Fidelity prediction:** `λ̂ = (1−p1q)^{N1q}(1−p2q)^{N2q}(1−p_ro)^n` for the *planned* circuit on the optimiser device (Level-1 model, §8.3).
4. **Regularisation:** `ε = ε_min + (ε_max − ε_min)·λ̂` with `ε_min = 0.02, ε_max = 0.25`. Rationale (a hypothesis to test, not an assumption): when predicted circuit fidelity is high the optimiser can afford exploration (larger ε); when it is low, trust the classical relaxation (smaller ε). The opposite mapping and a constant ε are compared (control arms).
5. **State:** `c̃_io = (1−ε)·c_io + ε/m_i` (`m_i = |E_i|+1`); per-group state `|φ_i⟩ = Σ_o √c̃_io |e_o⟩`; full state `⊗_i |φ_i⟩ ⊗ |0⟩_slack`. Every such state satisfies the **assignment (one-hot) constraints exactly**; capacity, budget and slack consistency are **not** guaranteed and are measured (`p_alloc_feas`, `p_qubo_consistent`).
6. **Compatibility with ansatz gates:** `CNOT/CZ` do not act as the identity at `θ = 0` and destroy the warm state; E1 therefore adds a gate kind `CRY(θ)` (controlled-RY, identity at θ=0, counted as 2 two-qubit gates) and a warm-state-compatible ansatz family (`RX/RY/RZ` + `CRY`, parameters initialised at 0 with small noise). Any other combination is flagged in the manifest as `warm_state_destroyed=true`.

**Comparison arms (all budget-matched):** (i) uniform superposition (`hadamard`); (ii) random parameters (`θ ~ U(−π, π)` on `zero` init); (iii) feasible one-hot (`onehot_w`, uniform); (iv) E1 warm start with fidelity-informed ε; (v) E1 with constant ε; (vi) E1 with inverted ε mapping; (vii) **classical control:** the LP solution rounded + local search (shows whether VQE adds anything beyond the relaxation).

**Measured outcomes:** evaluations until the first sampled feasible candidate within 5% (`norm_gap ≤ 0.05`) of the oracle; final `p_alloc_feas`, `p_qubo_consistent`, `norm_gap`, circuit evaluations, modelled latency, fraction of fallbacks. **Caveat to state in results:** because the relaxation is itself a classical solve, E1 cannot be presented as "quantum-only"; its value is the *incremental* benefit over arm (vii).

### 11.2 E2 — Graph-attention (GATv2) encoders

Implemented in pure PyTorch (dense masked attention; graphs have ≤ 16 nodes, so no `torch_geometric` dependency).

**GATv2 layer (dense):** for node features `h_i`, edge features `e_ij`, mask `m_ij`: `s_ij = aᵀ LeakyReLU(W_s h_i + W_t h_j + W_e e_ij)`, `α_ij = softmax_j(s_ij + log m_ij)`, `h_i' = σ(Σ_j α_ij W_v h_j)`; `H = 4` heads, width 64, 3 layers, residual + LayerNorm.

1. **PPO graph (job–resource compatibility):** nodes = up to `JOBS_Q_MAX = 16` queued jobs (features: n, depth, shots, slack, budget, f_min, priority, age) and up to `M_MAX_GRAPH = 8` backends (monitor estimates, price, queue, provisioned flag); edges = eligible pairs with `(est cost, exec time, f̂, p_late, p_fid, p_budget)`; global context vector joins at readout. SB3 integration: `Dict` observation space `{jobs, backends, edges, masks, context}` and a custom `BaseFeaturesExtractor`; the same 5-component `MultiDiscrete` action head. Parameter count is independent of the number of queued jobs and backends (up to padding limits).
2. **DDQN graph (Hamiltonian + coupling):** nodes = qubits (features: group position, group size, `h_k`, degree, `cost_k`, per-qubit gate counts), edge types `{interaction J_kl, device coupling}` handled by separate attention parameters (relational GATv2). **Permutation-equivariant Q-head:** `Q(RX/RY/RZ_q) = MLP_node(h_q)` (3 outputs per qubit), `Q(CNOT/CZ_(a,b)) = MLP_edge(h_a‖h_b‖e_ab)` (2 outputs per allowed edge), `Q(STOP/SET_INIT) = MLP_global(mean-pool h)`; the outputs are scattered into the canonical 256-slot vector, so the action table and masks are unchanged.
3. **Fidelity-prediction component (coordinated, not shared, by default):** an edge-regression head on the PPO graph predicts the realised fidelity of an eligible `(job, backend)` pair, trained supervised from observed executions (deployable feedback); its predictions become edge features in later steps. The DDQN uses the analytic `λ̂` (no learning). Ablation **E2b** shares the encoder between the PPO graph head and the fidelity head.

**Comparisons:** `PPO-MLP` vs `PPO-GAT`, `DDQN-MLP` vs `DDQN-GAT` with matched training budget and similar parameter counts (report counts). **Generalisation tests (never trained on):** (a) workload shift — heavy-tailed durations, different mixes, different arrival patterns; (b) backend-topology shift — 3–6 backends with parameters outside the training ranges (for PPO), optimiser-device topology `heavy_hex_like` and noise `p2q = 5e-2` (for DDQN). MLP baselines are given zero-padded inputs for fewer backends and cannot represent more than `M_MAX`; this limitation is part of the finding and is stated.

### 11.3 E3 — Pareto, AASF and Nash-bargaining allocation (three distinct concepts)

| Concept | Role in E3 | What it is **not** |
|---|---|---|
| **Pareto set** | the set of non-dominated allocations over the objective vector `f(x) ∈ R⁵` (all minimised): client net cost, client latency, expected SLA violations `Σ p_viol`, `−provider profit`, `−utilisation` | a selection rule |
| **AASF selection** | a reference-point rule that picks *one* candidate from a candidate pool: `s(x) = max_k w_k (f_k(x) − r_k) + ρ Σ_k w_k (f_k(x) − r_k)`, `w_k = 1/(nadir_k − ideal_k)`, `ρ = 1e-3`, reference point `r` from the preset/PPO strategy | an optimiser of a trade-off; can reach non-convex Pareto points |
| **Nash bargaining selection** | players = provider P and client aggregate C (optionally per priority class for fairness); normalised utilities `u_P, u_C ∈ [0,1]`; disagreement point `d = (u_P(x_fb), u_C(x_fb))` from the **classical fallback allocation** (CP-SAT on the `balanced` weighted sum); choose `x = argmax (u_P − d_P)(u_C − d_C)` among candidates with `u ≥ d`; if none dominates `d`, return the fallback | a generator of candidates; carries no guarantee on a discrete set |

**Candidate generation by iterated linearisation (one QUBO per iteration):** all five objectives are additive over assigned options, hence linear in `x`. Iteration `t`: scalarise `Σ_k w_k^t f_k(x)` with `w_P^t = ω_P/(u_P(x^t) − d_P + τ)`, `w_C^t = ω_C/(u_C(x^t) − d_C + τ)` (a Frank–Wolfe-style linearisation of `Σ ω log(u − d)`), build the corresponding QUBO (same builder, only the economic term changes), solve it with the configured route (VQE or CP-SAT), append the result to the candidate pool; stop after `K ≤ 5` iterations or when the Nash product stops improving. The pool also receives the fallback allocation and the allocations from the fixed weighted-sum presets. **No convergence guarantee is claimed** (each step is a non-convex integer solve); "time-sharing convexification across rounds" is a *hypothesis* for future analysis, not a result of this plan.

**Comparisons (same budgets):** fixed weighted-sum presets vs AASF-only vs Nash-only vs AASF+Nash. **Metrics:** hypervolume of the candidate pool (common reference point and normalisation, `hypervolume_nd` for ≤ 5 objectives via a documented inclusion–exclusion or WFG-style routine verified against brute-force on small sets), Nash product, provider profit (signed), client satisfaction (violation rate, net cost, latency), Jain fairness index across priority classes' satisfaction, utilisation, fallback frequency and the **K-fold solve overhead** (E3 multiplies solver calls by up to 5; reported separately).


---

## 12. Local Apple Silicon environment

### 12.1 Verification policy (replaces V1's "verified" claim)

The versions below are **candidate pins**. On 14–15 Dec 2026 they were checked against PyPI metadata only: existence, `Requires-Python`, declared dependency ranges, and cp312 macOS-arm64 wheel availability for the compiled packages (`torch`, `numpy`, `scipy`, `pandas`, `ortools`, `pennylane-lightning`); a cross-platform dependency dry-run resolved everything except `torch`/`stable-baselines3` (their Linux-only CUDA markers cannot be evaluated off-Mac). **Nothing was installed on a Mac.** A pin becomes **mandatory only after Phase 0 passes on the actual MacBook Air M2** (§12.4). If any step fails, the agent follows the relaxation procedure in §12.4 and records an ADR; it never edits a test to make an environment pass.

| Item | Candidate | Note |
|---|---|---|
| Python | 3.12.x (arm64) | `numpy 2.5.5`, `scipy 1.18.1` require ≥ 3.12 |
| macOS | ≥ 14 | the `torch 2.15.0` cp312 wheel is tagged `macosx_14_0_arm64`; on older macOS relax to `torch>=2.8,<2.15` (SB3 2.9.2 needs ≥ 2.8) |
| Architecture | arm64 native | `python -c "import platform; print(platform.machine())"` must print `arm64` |

### 12.2 Candidate dependency set (`requirements.candidate.txt`)

```text
numpy==2.5.5
scipy==1.18.1
pandas==3.1.2
matplotlib==3.11.2
pyyaml==6.0.4
pydantic==2.14.4
tqdm==4.70.1
pennylane==0.45.1
pennylane-lightning==0.45.0
torch==2.15.0
gymnasium==1.4.0
stable-baselines3==2.9.2
ortools==9.15.6755
protobuf==6.33.3
fastapi==0.168.0
uvicorn==0.56.0
sqlalchemy==2.1.10
streamlit==1.68.0
mlflow==3.18.1
httpx==0.29.0
```

`requirements-dev.txt`: `-r requirements.txt` and `pytest==9.2.0` (candidate). Notes: `protobuf==6.33.3` satisfies `ortools` (`>=6.33.1,<6.34`) and `streamlit` (`<8`); `pandas 3.x` has copy-on-write and a dedicated string dtype — no chained assignment, use `.loc`; `httpx` is needed by FastAPI's `TestClient`; no `pyarrow` (CSV/JSON only, large logs as `.csv.gz`); `scikit-learn` arrives transitively via `mlflow` and MUST NOT be imported by project code; E2 uses no `torch_geometric`.

### 12.3 One-time setup

```bash
brew install python@3.12                         # or pyenv install 3.12
cd qrapid && /opt/homebrew/bin/python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.candidate.txt -r requirements-dev.txt
pip install -e .
pip check                                        # must report: No broken requirements found.
python scripts/env_smoke_test.py                 # Phase 0 gate (below)
```

### 12.4 Phase 0 verification and relaxation procedure

`scripts/env_smoke_test.py` MUST: print Python/platform/arch/macOS version and every package version; run `pip check`; import every package; execute **functional** probes — a 4-qubit PennyLane QNode on `default.qubit` **and** `lightning.qubit` returning probabilities that sum to 1 (and whether `lightning.qubit` is natively arm64); a torch matmul and a backprop step on CPU (`torch.backends.mps` availability only logged); a 200-step SB3 PPO run on a trivial Gymnasium env; a CP-SAT toy model with status `OPTIMAL`; `scipy.optimize.minimize(method="COBYLA")`; `scipy.optimize.linprog(method="highs")`; FastAPI `TestClient` GET; `streamlit` import; an MLflow local run to `sqlite:///mlflow.db`. It writes `docs/ENV_REPORT.md` and, only if all probes pass, `requirements.lock` (`pip freeze`).

*Relaxation procedure if a probe fails:* (1) identify the failing package; (2) try the nearest older version inside the declared compatible range (one package at a time, never wholesale downgrade); (3) re-run the full smoke test; (4) record `docs/adr/ADR-000N-env-pin-change.md` (what failed, error text, chosen version, effect on contracts); (5) if the change alters an API used by the plan (e.g. PennyLane, SB3), open a deviation entry (§19.3). If no resolution after three attempts → `docs/BLOCKERS.md` and stop.

### 12.5 Runtime settings (`core/runtime.py::configure_runtime()`)

```python
os.environ.setdefault("OMP_NUM_THREADS", "4")        # M2: 4 performance cores
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
torch.set_num_threads(4); torch.set_default_dtype(torch.float32)
torch.use_deterministic_algorithms(True)             # CPU; fail loudly on nondeterministic ops
DEVICE = "cpu"                                       # tiny networks: CPU beats MPS; never "mps"/"cuda"
multiprocessing.set_start_method("spawn", force=True)
```

At most `N_WORKERS = 4` processes; inside workers `OMP_NUM_THREADS=1` and CP-SAT `num_workers=1` (single-process runs may use 4). Peak resident memory is read with `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` (**bytes on macOS, kilobytes on Linux** — the helper normalises this).

### 12.6 Resource constants (`core/constants.py`) and memory guard

```python
PY_VERSION_REQUIRED = (3, 12)
QUBIT_CAP_HARD = 14; QUBIT_CAP_TRAIN = 12; QUBIT_CAP_SMOKE = 9
MAX_OPTIONS_PER_JOB = 4; MAX_ELIGIBLE_PER_JOB = 3
K_MAX_GATES = 24; A_MAX = 256
STATE_DIM_DDQN = 48; OBS_DIM_PPO = 64
M_MAX = 4; M_MAX_GRAPH = 8; JOBS_Q_MAX = 16              # E2 padding limits
SHOTS_FINAL = 1024; SHOTS_STATE = 256
MEM_CEILING_MB = 512; N_WORKERS = 4
HORIZON_TICKS = 120; TICK_SECONDS = 60
```

```python
def statevector_bytes(n: int) -> int: ...                # 16 * 2**n  (complex128)
def memory_estimate_bytes(n: int, n_gates: int, mode: Literal["numpy", "pennylane_backprop", "pennylane_adjoint"]) -> int: ...
    # w_sim*16*2**n + [backprop]*n_gates*16*2**n + 3*8*2**n + n*2**n,  w_sim = 3 (numpy) or 4 (pennylane)  — factors measured in Phase 0
def assert_memory_ok(n: int, n_gates: int, mode: str, ceiling_mb: float = MEM_CEILING_MB) -> None: ...   # raises QubitBudgetExceeded
```

`qubit_count(instance)` (single source of truth) includes slack bits: `n = Σ_i(|E_i| + [allow_defer]) + Σ_{j∈S} L_j`, where `S` is the set of backends whose capacity constraint is **binding and not pairwise-exact** (§14.3). The caps exist for **speed**, not RAM: `M(14) = 256 KiB`. The memory guard exists for the guarded `--allow-large` studies and to catch mistakes.

### 12.7 `Makefile` targets (create exactly)

```makefile
PY=.venv/bin/python
setup:        ; python3.12 -m venv .venv && .venv/bin/pip install -r requirements.candidate.txt -r requirements-dev.txt && .venv/bin/pip install -e .
env-check:    ; $(PY) scripts/env_smoke_test.py
calibrate:    ; $(PY) scripts/calibrate_timing.py
test:         ; $(PY) -m pytest -q
gate-%:       ; $(PY) -m pytest -q -m "gate$*" --maxfail=1 -p no:cacheprovider
smoke:        ; $(PY) experiments/run_all_benchmarks.py --profile smoke
bench:        ; $(PY) experiments/run_all_benchmarks.py --profile standard
bench-full:   ; $(PY) experiments/run_all_benchmarks.py --profile full
api:          ; .venv/bin/uvicorn qrapid.api.main:app --reload --port 8000
dash:         ; .venv/bin/streamlit run dashboard/app.py
mlflow-ui:    ; .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`pytest.ini` registers markers `gate0 … gate12`, `review`, `slow`, `soft`. A failing **hard** gate blocks progress; a `soft` test appends to `docs/FINDINGS.md` and does not block.

### 12.8 Laptop feasibility budget (planning estimates; every number marked *(measure)* is replaced by `calibration.json`)

| Resource | Plan |
|---|---|
| Memory | per worker ≤ 1.5 GB RSS *(measure; torch import dominates)*; 4 workers ≤ 6 GB; dashboard/MLflow ≤ 1 GB; leaves ≥ 8 GB headroom |
| Quantum evaluation cost | FastSim order of 1 ms per circuit evaluation at n = 12, g = 24; PennyLane order of 10–50 ms *(measure)* |
| DDQN training | ≈ 24 steps × (6 + 1) evaluations ≈ 170 evaluations/episode ⇒ order of 0.2–0.5 s/episode ⇒ 3,000 episodes in about 0.2–0.5 h *(measure)* |
| PPO training (classical route) | dominated by CP-SAT/greedy and simulator ⇒ order of 1–5 ms/step |
| PPO training (real VQE route) | order of 0.1–0.5 s per quantum-route step ⇒ real-VQE-only training of 100k steps may take 3–14 h *(measure)* — drives the Mode R/S decision (§15.3) |
| Full `standard` benchmark profile | target ≤ 12 h unattended on 4 workers; `run_all_benchmarks.py --estimate` projects the runtime from `calibration.json` and refuses to start if it exceeds `--max-hours` |

The design is realistic on a 16 GB M2 *if* instance sizes stay under the caps; if calibration shows a budget is unattainable, profile sizes shrink (fewer configurations/seeds) and the loss in statistical power is stated, rather than lifting caps or cutting baselines.


---

## 13. Exact repository structure

All domain packages live under `src/qrapid/` (src-layout; importable as `qrapid.envs`, `qrapid.quantum`, `qrapid.agents`, `qrapid.baselines`, …). `configs/`, `experiments/`, `dashboard/`, `tests/`, `scripts/`, `docs/` are top-level.

```text
qrapid/
├── AGENTS.md                              # §21.1 (short, root rules)
├── Q_RAPID_IMPLEMENTATION_PLAN_V2.md      # this file
├── README.md                              # human quickstart (≤ 80 lines)
├── pyproject.toml                         # src-layout package, console entry `qrapid`
├── requirements.candidate.txt             # §12.2 (candidate pins)
├── requirements.txt                       # written in Phase 0 from the verified lock (becomes mandatory)
├── requirements-dev.txt
├── requirements.lock                      # pip freeze, Phase 0
├── pytest.ini
├── Makefile
├── .gitignore                             # .venv, mlruns, mlflow.db, results, models, data/traces, __pycache__
├── configs/
│   ├── default.yaml                       # caps, penalties, weights, timing constants, thresholds
│   ├── backends/catalog_default.yaml      # §7.2 + noise params with provenance labels (§8.1)
│   ├── backends/catalog_ood_topologies.yaml   # unseen catalogues for E2/OOD tests
│   ├── optimizer_devices.yaml             # train / held-out optimiser-device specs (§6.3, §8.3)
│   ├── scenarios/{steady,burst,degradation,outage,price_shock,mixed}.yaml   # families + parameter ranges
│   ├── splits.yaml                        # train/val/test/OOD config-draw rules and seed streams (§16.1)
│   ├── objective_presets.yaml             # §7.5
│   ├── solver_budgets.yaml                # §14.8
│   ├── agents/{ddqn,ppo,surrogate}.yaml
│   ├── extensions/{e1_warmstart,e2_graph,e3_bargaining}.yaml   # all `enabled: false`
│   └── profiles/{smoke,standard,full}.yaml
├── scripts/
│   ├── env_smoke_test.py                  # Phase 0 gate
│   ├── calibrate_timing.py                # writes calibration.json (timing, memory factors, S_P scale)
│   ├── make_solver_dataset.py             # collects REAL solver outcomes for the surrogate (§15.2)
│   └── verify_no_leakage.py               # static + runtime leak audit (§20)
├── data/                                  # generated; gitignored except .gitkeep
│   ├── traces/{train,val,test,ood_workload,ood_topology}/
│   └── solver_dataset/
├── models/                                # versioned checkpoints: models/<agent>/<run_id>/{step_N.*, manifest.json}
├── src/qrapid/
│   ├── __init__.py
│   ├── core/{constants,errors,runtime,config,types,logging_utils,seeding,manifest}.py
│   ├── envs/
│   │   ├── backends.py                    # BackendModel: drift, outage, price, queue uncertainty
│   │   ├── noise.py                       # execution-noise formulas (§8.2), optimiser-device noise L0/L1/L2 (§8.3)
│   │   ├── workload.py                    # WorkloadGenerator, job mixes
│   │   ├── traces.py                      # ScenarioTrace generation/replay, common random numbers (§7.8)
│   │   ├── qaas_sim.py                    # QaaSSimulator
│   │   ├── qaas_env.py                    # QaaSOrchestrationEnv (gymnasium) for PPO
│   │   ├── circuit_env.py                 # AnsatzDesignEnv (gymnasium) for DDQN
│   │   └── instance_factory.py            # Track-A instance generator (with device/noise randomisation)
│   ├── allocation/{model,costs,feasibility,eligibility}.py
│   ├── quantum/
│   │   ├── qubo.py  ising.py  ansatz.py  engines.py  vqe.py  qaoa.py  sampling.py  decoder.py
│   │   └── resources.py                   # statevector/peak memory, gate and depth accounting (VQE + QAOA)
│   ├── solvers/{cpsat,heuristics,fallback}.py
│   ├── surrogate/
│   │   ├── features.py                    # observable feature extractor
│   │   ├── perf_model.py                  # deep-ensemble SolverPerfModel (torch)
│   │   ├── shift.py                       # distribution-shift detectors
│   │   └── recalibrate.py                 # real-VQE recalibration loop
│   ├── agents/
│   │   ├── observable.py                  # ObservableState (the ONLY input of observation builders)
│   │   ├── features.py                    # hamiltonian_features(), ppo_observation(), ddqn_state()
│   │   ├── rewards.py                     # ppo_reward(), ddqn_reward(R_obs | R_priv)
│   │   ├── ddqn.py  circuit_controller.py  ppo_train.py
│   ├── raqo/orchestrator.py               # RAQOOrchestrator (full closed loop, S1–S7 wiring)
│   ├── baselines/{schedulers,policies}.py
│   ├── extensions/
│   │   ├── e1_warmstart.py  e2_graph_agents.py  e3_bargaining.py
│   │   └── nn/gatv2.py
│   ├── eval/{splits,protocol,analysis_plan}.py
│   ├── metrics/{collectors,stats,pareto,plots,tables}.py
│   ├── api/{main,schemas,db}.py
│   └── tracking/mlflow_utils.py
├── experiments/
│   ├── run_all_benchmarks.py              # MASTER SCRIPT (§16.10)
│   ├── train_ddqn.py  train_ppo.py  train_surrogate.py
│   ├── track_a_solver_benchmark.py  track_b_orchestration.py
│   ├── study_noise_adaptivity.py  study_surrogate_validity.py  study_penalty_weight_sensitivity.py
│   ├── ext_e1.py  ext_e2.py  ext_e3.py
│   └── aggregate_and_plot.py
├── dashboard/{app.py, pages/{1_Live_Simulation,2_Solver_Benchmarks,3_Orchestration_Results,4_Surrogate_Audit}.py}
├── docs/
│   ├── ENV_REPORT.md  FINDINGS.md  THREATS_TO_VALIDITY.md  ANALYSIS_PLAN.md  DEVIATIONS.md  BLOCKERS.md
│   ├── adr/ADR-0000-template.md
│   └── reviews/R1_qubo_ising.md  R2_quantum_vqe.md  R3_ddqn.md  R4_ppo.md  R5_raqo_integration.md  R6_evaluation.md  R7_extensions.md
├── results/                               # run outputs (gitignored)
└── tests/
    ├── conftest.py                        # fixtures: tiny_instance, rng, engines, golden vectors
    ├── test_phase0_env.py … test_phase12_release.py   # one file per phase (names in §20)
    ├── golden/                            # G-A … G-D golden vectors (JSON)
    └── integration/{test_s1_end_to_end.py, test_s6_end_to_end.py, test_resume.py, test_determinism.py}
```


---

## 14. Module contracts and interfaces

> Signature rule: the signatures below are binding. Additional keyword arguments with defaults are allowed; removing or renaming anything is not. Signatures are interface specifications, **not** implementations; no module body is provided in this plan.


### 14.1 Global conventions (apply to every module)

1. **Bit/qubit ordering (critical).** QUBO variable `k` ↔ qubit/wire `k`. For a basis-state index `b ∈ [0, 2^n)`, the bit of variable `k` is `(b >> (n-1-k)) & 1` (variable 0 is the **most significant** bit). This matches PennyLane's `qml.probs()` ordering (wire 0 = most significant). Helper: `bits_matrix(n) -> np.ndarray[uint8] shape (2**n, n)`; row `b` gives `x_0 … x_{n-1}`.
2. **Spin convention.** `x = (1 − Z)/2`, i.e. bit 0 ↔ Z eigenvalue +1, bit 1 ↔ Z eigenvalue −1 (`z = 1 − 2x`). Never use the opposite convention anywhere in the repo.
3. **Dtypes.** Physics/optimisation arrays: `float64`/`complex128`. Torch tensors: `float32`. Gymnasium observation spaces: `float32`.
4. **Randomness.** Functions accept `rng: np.random.Generator` (or `seed: int`) explicitly. Create with `np.random.default_rng(seed)`; derive child streams with `rng.spawn(k)` or `SeedSequence`. Seeds are logged in every result row.
5. **Time.** Simulator time is integer **ticks** (1 tick = 60 simulated seconds). Execution durations are floats in ticks.
6. **Money.** Abstract currency units (float). Never mix with real prices.
7. **Normalisation.** Every objective term is normalised to ≈ [0, 1] before weighting (formulas in §5.3). Rewards are clipped to [−10, 10].
8. **No hidden global state.** No module-level mutable singletons except the logger and the MLflow client wrapper.
9. **Configuration.** YAML → pydantic models (`qrapid.core.config`). Precedence: `configs/default.yaml` < profile YAML < CLI overrides. The fully resolved config is saved to every result folder as `config_snapshot.yaml`.
10. **Errors.** Use `qrapid.core.errors`: `QubitBudgetExceeded(n, cap)`, `InfeasibleInstance`, `ContractError` (shape/dtype violations; raise, never coerce silently).
11. **Docstrings** state array shapes, e.g. `probs: (2**n,) float64`.
12. **Oracle vs non-oracle information.** Exact brute-force energies/optima (available because n ≤ 14) are used **only** for metrics, tests and normalisation of reported gaps. Agent states and rewards use only analytic bounds (§6.3) or observable quantities. Never feed an oracle value to an agent.

13. **Observation-mode flags.** `observation_mode = "shot_estimated"` (default for every agent input and deployable reward) or `"exact_sim"` (allowed **only** inside the optimiser's ideal-simulation objective and in metrics). A module that needs exact statevector quantities for an agent input MUST raise `ContractError`.
14. **Result-row provenance.** Every logged row carries `solver_mode ∈ {"real","surrogate"}`, `observation_mode`, `privileged_reward ∈ {0,1}`, `split`, `config_id`, `seed`, `train_seed`, `git_hash`, `config_hash`. Aggregation code MUST refuse rows with `solver_mode == "surrogate"` or `privileged_reward == 1` in any *reported* table (§17.5).



### 14.2 Domain types (`core/types.py`)

```python
BackendKind = Literal["qpu", "sim", "classical"]
Topology    = Literal["all_to_all", "line", "ring", "grid", "heavy_hex_like"]
DEFER = -1                                   # option index: job stays queued this round

@dataclass(frozen=True)
class Job:
    job_id: int; arrival_tick: int
    n_qubits: int; depth: int; n_1q: int; n_2q: int      # gate counts drive the fidelity model (§8.2)
    shots: int; deadline_tick: int; budget: float; min_fidelity: float
    priority: int                                         # 1..3
    classical_ok: bool

@dataclass(frozen=True)
class BackendSpec:
    name: str; kind: BackendKind; n_qubits: int; slots: int          # slots == capacity unit Q_j (q_i = 1)
    topology: Topology; native_2q: Literal["cz","ecr","cx","none"]
    p1q: float; p2q: float; p_ro: float; max_depth: int | None
    t_shot_s: float; price_per_s: float; energy_per_s: float; op_cost_per_s: float; prov_cost_per_tick: float
    recal_period_ticks: int; drift_theta: float; drift_sigma: float
    exec_sigma: float; queue_sigma_obs: float; ext_load_rate: float; ext_dur_mean: float
    mtbf_ticks: float | None; mttr_ticks: float | None
    provenance: dict[str, str]                            # every noise/queue field -> synthetic|literature_derived|measured

@dataclass
class BackendState:                                       # contains HIDDEN truth; never exposed to agents directly
    spec: BackendSpec
    p1q_true: float; p2q_true: float; p_ro_true: float
    available: bool; price_mult: float; provisioned: bool
    slot_free_at: list[float]; ext_backlog_ticks: float   # hidden external load
    p1q_est: float; p2q_est: float; p_ro_est: float; err_rel_sigma: float     # monitor view (lagged, noisy)
    queue_est_ticks: float; queue_sigma_ticks: float; price_est: float

@dataclass
class OptionEstimate:                                     # one (job, backend) pair at decision time
    backend_idx: int
    exec_ticks: float; exec_sigma_ticks: float; wait_ticks: float
    completion_tick: float; completion_sigma: float
    client_cost: float; energy: float
    est_fidelity: float; fid_sigma: float
    p_late: float; p_fid: float; p_budget: float; p_viol: float          # §5.2
    op_cost: float; provider_profit: float                                # signed
    free_slots_after: int

@dataclass
class AllocationInstance:
    jobs: list[Job]                          # window, 1..4 jobs
    backend_idx: list[int]                   # global indices of candidate backends (provisioned & available)
    options: list[list[OptionEstimate]]      # pruned eligible options per job (<= MAX_ELIGIBLE_PER_JOB)
    raw_cost: list[list[float]]              # §5.3
    defer_cost: list[float]
    capacity: np.ndarray                     # (M_local,) int64 free slots this round
    demand: np.ndarray                       # (N_w,) int64 (q_i)
    global_budget: float | None
    now_tick: int
    allow_defer: bool
    meta: dict                               # preset name, kappas, seed, pruning stats

@dataclass
class Allocation:
    assign: list[int]                        # option index per job, or DEFER
    feasible: bool
    objective: float                         # raw objective sum_i raw_cost[i][assign[i]] (defer_cost for DEFER)

@dataclass
class RoundSolution:
    allocation: Allocation
    solver_used: Literal["vqe", "cpsat", "greedy", "defer_all"]
    solver_mode: Literal["real", "surrogate"]
    fallback_reason: str
    n_qubits: int                            # 0 if classical route
    budget_level: int
    n_circuit_evals: int; n_1q: int; n_2q: int; depth: int
    p_alloc_feas: float | None; p_qubo_consistent: float | None
    quantum_candidate_feasible: bool | None; quantum_candidate_objective: float | None
    greedy_objective: float | None; oracle_objective: float | None        # oracle only in benchmark mode
    modelled_latency_s: float                # §7.6 (used inside simulated time)
    laptop_wall_s: dict[str, float]          # {"instance","qubo","design","vqe","decode","cpsat","total"}
    telemetry: "SolverTelemetry"
```

### 14.3 Allocation model (`allocation/`)

```python
def eligible_options(job: Job, backends: list[BackendState], now: int, opt_latency_s: float,
                     weights: ObjectiveWeights, chance: ChanceConfig) -> list[OptionEstimate]: ...
    # hard checks (§7.4) + chance constraints (§5.2); returns options sorted by raw_cost; None-safe

def plan_capacity_encoding(options_by_job: list[list[OptionEstimate]], capacity: np.ndarray, demand: np.ndarray
                           ) -> dict[int, Literal["none", "pairwise", "slack"]]: ...
    # per local backend j: "none" if sum of demands of jobs having an option on j <= capacity[j] (constraint cannot bind);
    # "pairwise" if binding and capacity_pairwise_is_exact; else "slack"

def qubit_count(options_by_job, capacity, demand, allow_defer: bool) -> int: ...
    # sum_i (|E_i| + allow_defer) + sum_{j: "slack"} ceil(log2(capacity[j] + 1))

def build_instance(queue, backends, now, weights, policy, qubit_cap, *, allow_defer=True, opt_latency_s=0.0,
                   chance=ChanceConfig(), max_eligible=MAX_ELIGIBLE_PER_JOB, global_budget=None
                   ) -> tuple[AllocationInstance | None, list[Job]]: ...
```

`build_instance` window rule (replaces V1's slack-blind rule): order the queue by `policy`; keep a running candidate set; for each job compute its pruned options; tentatively add the job and **recompute `qubit_count` for the whole tentative window** (capacity classes may change); keep the job iff the count is `≤ qubit_cap`, otherwise skip it (continue scanning; later, smaller jobs may fit). Jobs with no eligible option stay queued. Returns `(None, queue)` if the window is empty. The count of jobs skipped for cap reasons and the options pruned by `max_eligible` are written to `meta`.

```python
def capacity_pairwise_is_exact(options_by_job, capacity, demand) -> bool: ...   # brute force over subsets of the jobs that can use each backend (<= 16 subsets)
def check_allocation(inst: AllocationInstance, assign: list[int]) -> tuple[bool, list[str]]: ...
    # hard constraints: exactly one choice per job (DEFER only if allow_defer); per-backend demand <= capacity; global budget
def feasible_mask_bits(inst, var_index, n) -> np.ndarray: ...       # (2**n,) bool, slack bits ignored
```

### 14.4 Costs (`allocation/costs.py`)

`raw_cost_matrix(options_by_job, weights, now, defer_inputs) -> (list[list[float]], list[float])` implements §5.3 exactly (signed `P̂`, single `p_viol` penalty, `Q̂` quality preference). Unit tests assert (i) negative profit yields a *higher* cost than zero profit, (ii) the term list contains no second SLA-violation proxy, (iii) `defer_cost ≥ 1`.

### 14.5 Simulator and traces (`envs/`)

```python
@dataclass
class ScenarioTrace:                         # pre-generated exogenous events (§7.8)
    family: str; config_id: str; seed: int; split: str
    arrivals: dict[int, list[Job]]; outages: list[tuple[int, int, int]]          # (backend, start, end)
    price_path: np.ndarray                   # (T, M) multipliers
    ext_load: np.ndarray                     # (T, M) hidden external work arriving per tick
    drift_noise: np.ndarray                  # (T, M, 3) OU innovations
    exec_noise_seed: int                     # per-(job,backend) streams derived from this
    content_hash: str

def generate_trace(family: str, config: dict, catalog: list[BackendSpec], seed: int, split: str) -> ScenarioTrace: ...
def save_trace(t: ScenarioTrace, path) -> None: ...
def load_trace(path) -> ScenarioTrace: ...                                       # verifies content_hash

class QaaSSimulator:
    def __init__(self, trace: ScenarioTrace, catalog: list[BackendSpec], feedback_mask: FeedbackMask | None = None): ...
    def reset(self) -> "ObservableState": ...
    def observable_state(self) -> "ObservableState": ...                          # the ONLY thing agents receive
    def queue(self) -> list[Job]: ...
    def backend_states(self) -> list[BackendState]: ...                           # hidden truth: for the environment/solver-building code, not agents
    def apply_provisioning(self, active: np.ndarray) -> float: ...                # returns provisioning cost this tick
    def execute(self, assignments: list[tuple[Job, int]], dispatch_delay_ticks: float) -> list["ExecutionRecord"]: ...
    def advance(self) -> "TickSummary": ...
    @property
    def done(self) -> bool: ...

@dataclass
class TickSummary:
    tick: int; n_arrived: int; n_completed: int; n_expired: int; n_deferred: int
    n_viol_late: int; n_viol_fid: int; n_viol_budget: int; n_viol_expired: int
    revenue: float; op_cost: float; prov_cost: float; refund: float; profit: float          # signed
    client_cost_net_sum: float; latency_norm_sum: float; quality_loss_sum: float
    energy_sum: float; busy_slot_ticks: float; prov_slot_ticks: float
    sla_pred_sum: float; sla_real_sum: float                                                 # predicted vs realised compliance
    brier_terms: list[tuple[float, int]]                                                     # (p_viol at dispatch, realised violation)
    opt_latency_ticks: float
```

`calibrate_arrival_rate(catalog, target_util=0.7, seed=0) -> float` and `calibrate_profit_scale(...) -> float` (S_P) write to `calibration.json`.



### 14.6 QUBO and Ising contracts

See §9.1 (`QuboBuilder`, `QuboProblem`, penalties, tuner) and §9.2 (`IsingProblem`, `qubo_to_ising`, `ising_energies`, `pauli_terms`).


### 14.7 `quantum/ansatz.py`, `quantum/engines.py`, `quantum/resources.py`

```python
GateKind = Literal["RX", "RY", "RZ", "CNOT", "CZ", "CRY"]    # "CRY" (controlled-RY, identity at theta=0, 2 two-qubit gates) is enabled ONLY by extension E1
InitKind = Literal["zero", "hadamard", "onehot_w"]

@dataclass(frozen=True)
class GateOp:
    kind: GateKind
    wires: tuple[int, ...]            # (q,) or (control, target) / (a, b)
    param_idx: int | None             # index into theta for RX/RY/RZ, None for CNOT/CZ

@dataclass(frozen=True)
class AnsatzSpec:
    n_qubits: int
    init: InitKind
    ops: tuple[GateOp, ...] = ()
    def n_params(self) -> int: ...                   # number of parametrised gates
    def depth(self) -> int: ...                      # ASAP layering over qubits (init excluded)
    def n_two_qubit(self, qp: QuboProblem | None = None) -> int: ...  # entanglers + init cost; onehot_w init costs sum_g (m_g - 1) two-qubit gates (documented W-state cost)
    def appended(self, op: GateOp) -> "AnsatzSpec": ...
    def to_dict(self) -> dict: ...
    @staticmethod
    def from_dict(d: dict) -> "AnsatzSpec": ...

def initial_state(spec: AnsatzSpec, qp: QuboProblem) -> np.ndarray: ...   # (2**n,) complex128
#   "zero": |0...0>;  "hadamard": |+>^n;
#   "onehot_w": tensor product over job groups of uniform superpositions over the group's m one-hot basis states (amplitude 1/sqrt(m)),
#               slack qubits in |0>. Every such state satisfies every assignment (one-hot) constraint exactly.

def fixed_hea(n: int, layers: int, edges: list[tuple[int, int]], init: InitKind = "hadamard") -> AnsatzSpec: ...
#   each layer: RY on every qubit (n params) then CZ on every edge in `edges` (in sorted order); params = n * layers
def device_edges(topology: Literal["all_to_all", "line", "ring", "grid", "heavy_hex_like"], n: int) -> list[tuple[int, int]]: ...   # "grid": near-square lattice; "heavy_hex_like": degree<=3 heavy-hex-style graph on n nodes (documented construction, deterministic)
@dataclass(frozen=True)
class OptimizerDeviceSpec:
    topology: Literal["all_to_all", "line", "ring", "grid", "heavy_hex_like"] = "ring"   # default; "all_to_all" is the `no_hw_mask` ablation
    p1q: float = 0.0; p2q: float = 0.0; p_ro: float = 0.0       # §8.3
    native_2q: Literal["cz", "cx", "ecr"] = "cz"
    noise_level: Literal[0, 1, 2] = 0                          # 0 ideal, 1 global-depolarising + readout, 2 density-matrix validation (n <= 8)
    provenance: str = "synthetic"
```

**DDQN discrete circuit-action space (fixed size `A_MAX = 256`, padded and masked).**

```python
@dataclass(frozen=True)
class CircuitAction:
    kind: Literal["STOP", "SET_INIT_ZERO", "SET_INIT_H", "SET_INIT_ONEHOT",
                  "ADD_RX", "ADD_RY", "ADD_RZ", "ADD_CNOT", "ADD_CZ"]
    q: int | None = None
    edge: tuple[int, int] | None = None     # (a, b) with a < b

def build_action_table(n: int, allowed_edges: list[tuple[int, int]]) -> list[CircuitAction]: ...
def action_mask(spec: AnsatzSpec, table: list[CircuitAction], budget: BudgetLevel,
                init_chosen: bool, last_op: GateOp | None) -> np.ndarray: ...   # (A_MAX,) bool
```

Canonical index layout (identical in env, agent, tests):

| index range | meaning |
|---|---|
| `0` | `STOP` |
| `1, 2, 3` | `SET_INIT_ZERO`, `SET_INIT_H`, `SET_INIT_ONEHOT` |
| `4 + 3q + {0,1,2}` | `ADD_RX(q)`, `ADD_RY(q)`, `ADD_RZ(q)` for `q = 0..n−1` |
| `4 + 3n + 2e + {0,1}` | `ADD_CNOT(a,b)`, `ADD_CZ(a,b)` for the `e`-th allowed edge (sorted lexicographically) |
| remainder up to 255 | padding, always masked |

Size: `4 + 3n + 2|E| ≤ 256` holds for n ≤ 14 (|E| ≤ 91 → 228).
`allowed_edges = {(k,l): J_kl ≠ 0 (interaction graph)} ∩ device_edges(topology, n)` — a QUBO coupling with no device edge simply has no entangler action (this is the hardware-aware constraint).

Mask rules (`action_mask`):
1. Before the init is chosen (step 0): only `SET_INIT_*` legal. After: `SET_INIT_*` illegal.
2. `ADD_*` legal iff `len(ops) < budget.max_gates`; entanglers additionally illegal if they equal the previous op (same kind and wires; `CNOT·CNOT = I`).
3. `STOP` legal iff `n_params ≥ 1`.
4. Padding indices always illegal. At least one action is always legal (assert; otherwise the episode terminates with `STOP`-equivalent).

**Engines.**

```python
class Engine(Protocol):
    name: str
    def probs(self, spec: AnsatzSpec, theta: np.ndarray, init_state: np.ndarray) -> np.ndarray: ...   # (2**n,) float64, sums to 1

class FastSimEngine:            # NumPy reference-speed engine, used in DDQN training and Track A loops
    def __init__(self, n: int): ...                 # raises QubitBudgetExceeded if n > QUBIT_CAP_HARD
    def statevector(self, spec, theta, init_state) -> np.ndarray: ...   # (2**n,) complex128
    def probs(self, spec, theta, init_state) -> np.ndarray: ...
# Gate matrices (same convention as PennyLane): RX(t)=[[c,-i s],[-i s,c]], RY(t)=[[c,-s],[s,c]], RZ(t)=diag(e^{-it/2}, e^{it/2}), c=cos(t/2), s=sin(t/2).
# Apply single-qubit gates with np.tensordot on a (2,)*n tensor then np.moveaxis; CZ: multiply the (ctrl=1,tgt=1) slice by -1; CNOT: swap the (ctrl=1,tgt=0/1) slices.

class PennyLaneEngine:          # reference implementation + gradient path
    def __init__(self, n: int, device: Literal["default.qubit", "lightning.qubit"] = "default.qubit"): ...
    def probs(self, spec, theta, init_state) -> np.ndarray: ...
    def value_and_grad(self, spec, theta: np.ndarray, e_diag: np.ndarray) -> tuple[float, np.ndarray]:
        """torch interface + backprop: E = (probs * e_diag).sum(); returns (E, dE/dtheta)."""
# Circuit: qml.StatePrep(init_state, wires=range(n)); apply ops in order; return qml.probs(wires=range(n)).

class NoisyEngineWrapper:       # Level 1 (§8.3) when device.noise_level == 1
    def probs(self, spec, theta, init_state) -> np.ndarray:
        # lam = (1-p1q)**N1q * (1-p2q)**N2q ;  p = lam*p_ideal + (1-lam)/2**n ;  then per-qubit readout flip R=[[1-p_ro,p_ro],[p_ro,1-p_ro]] via tensordot
class DensityMatrixReference:   # Level 2 validation only, n <= 8: per-gate depolarising channels on a 4**n density matrix
    def probs(self, spec, theta, init_state) -> np.ndarray: ...
```

**Level-1 vs Level-2 requirement:** on 50 random `(spec, θ, init)` triples with `n ≤ 8`, the total-variation distance between `NoisyEngineWrapper` and `DensityMatrixReference` probabilities and the difference in `p_alloc_feas` are **measured and recorded** (no pass/fail threshold — they quantify the approximation error that goes into the threats-to-validity section).

**Parity requirement:** `FastSimEngine.probs` and `PennyLaneEngine.probs` agree within `1e-9` (max abs difference) on 100 random `(spec, theta, init)` triples for `n ∈ {4, 8, 12}`.


```python
# quantum/resources.py — memory and gate accounting
def circuit_counts(spec: AnsatzSpec, qp: QuboProblem | None) -> dict:  # {"n_1q","n_2q","depth","init_n_2q"}; CRY counts 2 two-qubit gates
def qaoa_gate_counts(ip: IsingProblem, p: int, device: OptimizerDeviceSpec, mixer: Literal["x", "xy"] = "x") -> dict:
    """Pauli-decomposition accounting for QAOA (below). Returns {"n_1q","n_2q","depth","routing_swaps","ideal_n_2q"}."""
```

**QAOA gate accounting (explicit).** The diagonal cost Hamiltonian is decomposed into Pauli-Z terms `H_C = offset + Σ_k h_k Z_k + Σ_{k<l} J_kl Z_k Z_l`. One cost layer is `U_C(γ) = Π_k RZ_k(2γ h_k) · Π_{(k,l): J_kl≠0} exp(−iγ J_kl Z_k Z_l)`; each ZZ term is `CNOT(k,l)·RZ_l(2γ J_kl)·CNOT(k,l)` (2 two-qubit gates; 1 if the device has a native `RZZ`, not assumed). The `x` mixer is `Π_k RX_k(2β)` (`n` single-qubit gates). Per layer: `n_1q = (#nonzero h) + |E_J| + n`, `ideal_n_2q = 2·|E_J|`. **Routing:** on a device with topology graph `G_dev`, each interaction `(k,l)` at graph distance `d_kl` adds `3·(d_kl − 1)` two-qubit gates (SWAP = 3 CNOT), a deliberately simple upper bound that ignores qubit reordering; `routing_swaps` reports the swap count. Depth is the ASAP layering of the decomposed circuit (not `p`). Two accounting modes are reported side by side: **ideal statevector** (exact diagonal phase, all-to-all, noiseless — what the simulator executes) and **hardware-realistic** (decomposed + routed + Level-1 noise). Dense one-hot Hamiltonians (cliques per job, conflict edges) make `|E_J|` large; the accounting makes QAOA's circuit cost visible next to VQE's `n·L` HEA.

**QAOA mixer and feasibility limitations.** The standard `x` mixer does not preserve the one-hot subspace, so QAOA from `|+⟩^n` spreads probability onto assignment-infeasible states and `p_alloc_feas` can be small; this is reported, not hidden. The optional `xy` mixer (ring of `exp(−iβ(XX+YY)/2)` within each job group, started from the `onehot_w` state) preserves each group's Hamming weight (assignment feasibility) at higher gate cost (≈ `2` two-qubit gates per XY term, counted); it does **not** preserve capacity or budget feasibility either.

**Initialisation caveat (all circuits).** `onehot_w` initialisation satisfies the **assignment (one-hot) constraint only**; capacity, budget, slack consistency and any other constraint can still be violated and are measured through `p_alloc_feas` and `p_qubo_consistent`.

### 14.8 `quantum/vqe.py`, `qaoa.py`, `sampling.py`, `decoder.py` and budget levels

```python
@dataclass
class VQEConfig:
    optimizer: Literal["cobyla", "adam", "spsa"] = "cobyla"     # adam needs PennyLaneEngine + ideal mode
    mode: Literal["ideal", "shot"] = "ideal"
    max_evals: int = 150; shots_final: int = 1024; shots_in_loop: int = 256     # shots_in_loop used only in "shot" mode
    time_limit_s: float = 5.0                                    # laptop safety limit
    patience: int = 20; tol: float = 1e-4                        # convergence: best normalised energy
    theta_init: Literal["zeros", "small_normal", "uniform"] = "small_normal"; init_scale: float = 0.1
    adam_lr: float = 0.05; seed: int = 0

@dataclass
class VQEResult:
    theta: np.ndarray; energy_trace: list[float]                 # best-so-far, non-increasing
    best_energy: float; best_energy_norm: float                  # (E - e_lb)/(e_ub - e_lb)
    probs: np.ndarray                                            # (2**n,)
    samples: np.ndarray                                          # (shots_final, n) uint8, shot noise only here
    n_evals: int; laptop_wall_s: float; converged: bool; timed_out: bool
    p_alloc_feas: float; p_qubo_consistent: float
    spec: AnsatzSpec; counts: dict                               # circuit_counts(...)

def run_vqe(qp: QuboProblem, spec: AnsatzSpec, engine: Engine, cfg: VQEConfig,
            rng: np.random.Generator, theta0: np.ndarray | None = None) -> VQEResult: ...
def run_qaoa(qp: QuboProblem, p: int, cfg: VQEConfig, rng: np.random.Generator,
             device: OptimizerDeviceSpec, mixer: Literal["x", "xy"] = "x") -> VQEResult: ...   # NumPy; counts via qaoa_gate_counts
```

The VQE loop is the algorithm of §6.4. Candidate handling:

```python
@dataclass
class Candidate:
    bits: np.ndarray; count: int; qubo_energy: float; feasible: bool; consistent: bool; objective: float | None
def rank_candidates(samples: np.ndarray, qp: QuboProblem, top_k: int = 64) -> list[Candidate]: ...   # feasible first (asc objective, desc count), then infeasible (asc energy)
def best_feasible(cands: list[Candidate]) -> Candidate | None: ...
def decode_bits(bits: np.ndarray, qp: QuboProblem) -> Allocation: ...
```

`configs/solver_budgets.yaml` (budgets count **all** circuit evaluations, DDQN construction included):

| level | `max_evals` | `max_gates` | `shots_final` | `time_limit_s` |
|---|---|---|---|---|
| 0 | 60 | 10 | 512 | 2 |
| 1 | 150 | 16 | 1024 | 5 |
| 2 | 300 | 24 | 2048 | 10 |

Every VQE-family comparator receives the same level.

### 14.9 Agents (`agents/`, `envs/qaas_env.py`, `envs/circuit_env.py`)

```python
@dataclass(frozen=True)
class ObservableState:                       # the ONLY input accepted by ppo_observation(); built by QaaSSimulator.observable_state()
    backends: list["BackendObs"]             # per backend: free_slots_frac, f_ref_est, f_sigma, available, queue_est, queue_sigma, price_est, exec_ref, energy_ref, provisioned
    workload: "WorkloadObs"                  # 8 aggregates (§6.2)
    context: "ContextObs"                    # t/T, price_trend, backlog_age, sla_viol_ema, util_ema, deferral_ema
    telemetry: "SolverTelemetry"             # fallback_rate_ema, p_alloc_feas_ema, opt_latency_ema, gap_vs_greedy_ema, last_route, last_budget
    # no hidden fields exist on this type: no true error rates, no external backlog, no oracle, no surrogate output

def ppo_observation(s: ObservableState, mask: FeedbackMask | None = None) -> np.ndarray: ...   # (OBS_DIM_PPO=64,) float32
def hamiltonian_features(qp: QuboProblem, greedy_obj: float, device: OptimizerDeviceSpec, spec: AnsatzSpec) -> np.ndarray: ...   # slots 0-15, 41-47 of the DDQN state
def ddqn_state(qp, spec, shot_stats: "ShotStats", budget_used: "BudgetUse", device, greedy_obj) -> np.ndarray: ...             # (48,) float32

class QaaSOrchestrationEnv(gymnasium.Env):   # PPO environment
    observation_space = Box(-1.0, 1.0, (64,), float32)       # baseline MLP; E2 uses a Dict space
    action_space = MultiDiscrete([3, 4, 3, 3, 2])
    def __init__(self, traces: list[ScenarioTrace], system: "SystemSpec", solver_mode: Literal["real","surrogate"], seed: int): ...
    def reset(self, *, seed=None, options=None) -> tuple[np.ndarray, dict]: ...
    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]: ...   # info: TickSummary, RoundSolution, reward components

class AnsatzDesignEnv(gymnasium.Env):        # DDQN environment
    observation_space = Box(-1.0, 1.0, (48,), float32); action_space = Discrete(256)
    def __init__(self, instances: Iterable[QuboProblem], device_sampler, budget: BudgetLevel, reward: Literal["obs","priv"] = "obs", seed: int = 0): ...
    def action_masks(self) -> np.ndarray: ...                                    # (256,) bool
    def reset(self, *, seed=None, options=None): ...; def step(self, action): ...

class DDQNAgent:
    def __init__(self, cfg: DDQNConfig, seed: int): ...
    def act(self, state: np.ndarray, mask: np.ndarray, epsilon: float) -> int: ...      # epsilon-greedy over LEGAL actions
    def learn(self, batch: "Transitions") -> dict[str, float]: ...                      # Double-DQN, Huber
    def save(self, path) -> None: ...; @classmethod def load(cls, path) -> "DDQNAgent": ...   # weights, target, optimiser, replay, RNG states

class CircuitController:
    def __init__(self, mode: Literal["ddqn", "fixed_hea", "fixed_hea_onehot", "random", "e1_warm"], agent: DDQNAgent | None = None, **kw): ...
    def design(self, qp: QuboProblem, budget: BudgetLevel, device: OptimizerDeviceSpec, rng: np.random.Generator
               ) -> tuple[AnsatzSpec, int, np.ndarray]: ...      # (spec, construction_evals, theta_warm)

def train_ppo(cfg: PPOConfig, train_traces, val_traces, system: SystemSpec, solver_mode: str, run_dir: Path, resume: bool = True) -> Path: ...
def load_ppo(path: Path) -> "stable_baselines3.PPO": ...
def ppo_reward(summary: TickSummary, sol: RoundSolution, cfg: RewardConfig) -> tuple[float, dict[str, float]]: ...   # §5.5, components returned
def ddqn_reward(prev: "ShotStats", cur: "ShotStats", deltas: "ResourceDelta", terminal: bool, cfg: DDQNRewardConfig,
                kind: Literal["obs", "priv"], oracle_gap: float | None = None) -> float: ...                              # §6.3
```

`SystemSpec` encodes S1–S7 and variants (`orchestrator ∈ {heuristic, ppo, ppo_masked}`, `route_forced`, `controller_mode`, `feedback ∈ {on, off}`).

### 14.10 Solver-performance surrogate (`surrogate/`)

```python
@dataclass
class SolverOutcomeRecord:                 # one REAL solver run (collected by scripts/make_solver_dataset.py)
    features: np.ndarray                   # (F,) observable features (§15.2); no oracle quantities
    y_feasible: int                        # a feasible candidate was sampled
    y_gap: float | None                    # norm_gap vs oracle; LABEL only (oracle-assisted), None if infeasible
    y_latency_model_s: float               # modelled optimiser latency
    group_id: str                          # instance/trace group for leakage-free splits
    split: str; controller: str; budget_level: int

class SolverPerfModel:                     # deep ensemble, torch, CPU
    def __init__(self, n_members: int = 5, hidden: tuple[int, ...] = (128, 128), seed: int = 0): ...
    def fit(self, train: list[SolverOutcomeRecord], val: list[SolverOutcomeRecord]) -> dict[str, float]: ...
    def predict(self, feats: np.ndarray) -> "Prediction": ...      # Prediction: p_feas (+ epistemic std), gap mean/aleatoric var/epistemic var, log-latency mean/var
    def sample_outcome(self, feats: np.ndarray, rng) -> tuple[bool, float, float]: ...       # (feasible, norm_gap, latency_model_s) from the predictive distribution
    def calibration_report(self, held_out: list[SolverOutcomeRecord]) -> dict: ...            # coverage of 80/95% intervals, ECE, PIT, Brier, NLL, MAE of gap
class ShiftDetector:
    def fit(self, train_feats: np.ndarray) -> None: ...            # standardiser, kNN (k=5) distance quantiles
    def score(self, feats: np.ndarray, pred: "Prediction") -> tuple[bool, dict]: ...          # flagged if kNN-dist > q95 or ensemble epistemic std > q95
class Recalibrator:
    def maybe_recalibrate(self, pool: list[SolverOutcomeRecord], rolling_coverage: float) -> bool: ...   # triggers: >= 500 new real records or coverage < 0.7
def surrogate_outcome_to_solution(inst, outcome, env_privileged_reference) -> RoundSolution: ...        # §15.3; env-side only
```

### 14.11 RAQO orchestrator and baselines

```python
class RAQOOrchestrator:
    def __init__(self, system: SystemSpec, cfg: Config, ppo=None, ddqn: DDQNAgent | None = None, surrogate=None): ...
    def run_episode(self, trace: ScenarioTrace, rng, *, solver_mode: Literal["real","surrogate"] = "real",
                    collect: "ExperienceSink | None" = None) -> "EpisodeMetrics": ...
class HeuristicOrchestrator: ...           # S1/S3/S4 fixed policy
class FixedProvisioner: ...; class RandomPolicy: ...
def run_scheduler_baseline(name: str, trace: ScenarioTrace, cfg: Config, rng) -> "EpisodeMetrics": ...     # fcfs, round_robin, best_fit, min_min, greedy_window, cpsat_window, cpsat_full_queue
```

### 14.12 Metrics, statistics, plots (`metrics/`)

```python
@dataclass
class EpisodeMetrics:   # one row per (system, split, config_id, seed, train_seed)
    n_jobs; sla_real_rate; sla_pred_mean; brier_p_viol; client_cost_net_mean; latency_norm_mean; quality_loss_mean
    deferral_rate; expiry_rate; viol_late; viol_fid; viol_budget; viol_expired
    revenue; op_cost; prov_cost; refund; profit; utilisation; energy; joint_reward
    quantum_route_rate; fallback_rate; fallback_by_reason: dict; q_feasible_rate; p_alloc_feas_mean; p_qubo_consistent_mean
    norm_gap_vs_oracle_mean (benchmark mode); gap_vs_greedy_mean; circuits_evals_mean; n_2q_mean; depth_mean
    modelled_latency_mean_s; laptop_wall_total_s; laptop_wall_breakdown: dict
@dataclass
class SolverMetrics:    # one row per (instance, method, seed)
    n_qubits; budget_level; feasible_found; norm_gap; gap_vs_greedy; p_alloc_feas; p_qubo_consistent; expected_energy_norm
    n_evals; shots; depth; n_1q; n_2q; modelled_latency_s; laptop_wall_s; fallback_reason; converged; timed_out
def bootstrap_ci(x, stat=np.mean, n_boot=10_000, alpha=0.05, seed=0) -> tuple[float, float, float]: ...
def paired_wilcoxon(a, b) -> tuple[float, float]: ...                   # statistic, two-sided p (zero differences handled, ties reported)
def cliffs_delta_paired(a, b) -> float: ...; def hodges_lehmann_shift(a, b) -> float: ...; def cohens_dz(a, b) -> float: ...
def holm_bonferroni(pvals: dict[str, float], alpha=0.05) -> dict[str, tuple[float, bool]]: ...
def jain_fairness(x) -> float: ...; def brier(p, y) -> float: ...; def reliability_curve(p, y, bins=10) -> ...
def pareto_front(F: np.ndarray) -> np.ndarray: ...; def hypervolume(F: np.ndarray, ref: np.ndarray) -> float: ...   # exact for d <= 5 small sets (documented algorithm, cross-checked by brute-force)
```

### 14.13 API, database, dashboard, tracking

FastAPI (`api/main.py`): `POST /jobs` (validate, profile, enqueue → `{job_id}`), `GET /jobs/{id}`, `GET /resources`, `POST /rounds/run` (one orchestration round for a simulated or live queue, body: system id), `GET /metrics/summary`, `GET /health`. SQLAlchemy models (SQLite default via `DATABASE_URL=sqlite:///qrapid.db`; PostgreSQL supported by URL, not required): `jobs, resources, decisions (RoundSolution JSON), executions, metrics, experience`. Streamlit: pages for live simulation, solver benchmarks, orchestration results, surrogate audit; reads `results/<run_id>/` CSV/JSON and MLflow (`sqlite:///mlflow.db`). MLflow: one experiment per track; every run logs `config_snapshot.yaml`, `git_hash`, seeds, `env_info.json`, metrics and artefacts; model checkpoints are logged with their `manifest.json`.



### 14.14 Auxiliary types referenced above

```python
@dataclass(frozen=True)
class FeedbackMask:            # False => channel replaced by nominal catalogue values (monitor) or zeroed (outcomes, telemetry)
    monitor: bool = True; outcomes: bool = True; telemetry: bool = True
@dataclass(frozen=True)
class ChanceConfig:            # §5.2
    enabled: bool = True; tau_late: float = 0.25; tau_fid: float = 0.25; tau_budget: float = 0.25
@dataclass
class SolverTelemetry:         # EMAs updated after every round (alpha = 0.1)
    fallback_rate_ema: float; p_alloc_feas_ema: float; opt_latency_ema_ticks: float; gap_vs_greedy_ema: float
    last_route: int; last_budget: int
@dataclass
class ShotStats:               # shot-estimated quantities (§6.1): never exact statevector values
    e_norm_est: float; e_norm_best_est: float; p_feas_est: float; entropy_est: float
    best_feasible_objective: float | None; shots_used: int
@dataclass
class BudgetUse:    evals_used: int; max_evals: int; wall_used_s: float; limit_s: float
@dataclass
class ResourceDelta: d_depth: int; d_n2q: int; d_evals: int
@dataclass
class ExecutionRecord:
    job_id: int; backend_idx: int; start_tick: float; end_tick: float
    client_cost: float; realised_fidelity: float
    violated: bool; cause: Literal["none", "late", "fidelity", "budget"]
@dataclass
class RewardConfig:            # §5.5 weights and clipping
    w_c: float; w_l: float; w_s: float; w_q: float; w_p: float; w_u: float; w_e: float; w_o: float
    lam: float = 0.5; clip: float = 10.0; profit_scale: float = 1.0; profit_clip: float = 5.0
@dataclass
class DDQNRewardConfig:        # §6.3
    w1: float; w2: float; w3: float; w4: float; w5: float; w6: float; w_T: float; w_F: float
@dataclass
class DDQNConfig:  hidden: tuple[int, ...]; lr: float; gamma: float; replay: int; batch: int; target_sync: int; eps_start: float; eps_end: float; eps_frac: float; ev_step: int = 6
@dataclass
class PPOConfig:   net_arch: dict; n_steps: int; batch_size: int; n_epochs: int; gamma: float; gae_lambda: float; clip_range: float; ent_coef: float; lr: float; total_timesteps: int
@dataclass
class ScenarioConfig: family: str; params: dict; job_mix: dict; horizon_ticks: int = 120; config_id: str = ""
class ExperienceSink(Protocol):
    def append(self, record: dict) -> None: ...
@dataclass
class Prediction:   p_feas: float; p_feas_epistemic_std: float; gap_mu: float; gap_aleatoric_var: float; gap_epistemic_var: float; lat_mu: float; lat_var: float
```


```python
# Configuration and errors (core/config.py, core/errors.py)
class ObjectiveWeights(BaseModel): alpha: float; beta: float; gamma: float; delta: float; epsilon: float; eta: float; zeta: float
class PenaltyConfig(BaseModel):
    kappa_A: float = 2.0; kappa_B: float = 2.0; kappa_C: float = 2.0            # kappa_C reserved (global-budget encoding not used)
    capacity_mode: Literal["auto", "pairwise", "slack"] = "auto"
    global_budget_mode: Literal["decoder"] = "decoder"    # global budget is a hard decoder/feasibility check, not a QUBO term
    tune: bool = False                         # ONLINE must be False (tuning needs an oracle); True only offline (Gate 3, Track-A penalty study)
    kappa_max: float = 16.0; kappa_growth: float = 1.5; max_ratio_to_cmax: float = 20.0
class BudgetLevel(BaseModel): max_evals: int; max_gates: int; shots_final: int; time_limit_s: float
class Config(BaseModel):
    seed: int = 0; qubit_cap_hard: int = 14; qubit_cap_train: int = 12
    penalties: PenaltyConfig; budgets: dict[int, BudgetLevel]; chance: "ChanceConfig"; reward: RewardConfig
    opt_device_timing: dict                    # {"shots_per_eval":1024,"t_shot_s":0.0005,"t_overhead_s":0.3}
    cpsat_time_limit_s: float = 1.0; extensions: dict[str, bool]   # e1/e2/e3, all False by default
def load_config(path, overrides: dict | None = None) -> Config: ...
class QubitBudgetExceeded(Exception): ...    # (n, cap)
class InfeasibleInstance(Exception): ...
class ContractError(Exception): ...           # shape/dtype/observability violations; raise, never coerce

# Simulator helpers (envs/backends.py, envs/workload.py)
class BackendModel:
    def __init__(self, spec: BackendSpec, rng: np.random.Generator): ...
    def step(self, tick: int, trace: ScenarioTrace, idx: int) -> None: ...               # drift/recalibration, outage, price, external load
    def observe(self, feedback_mask: FeedbackMask | None) -> tuple[float, float, float, float]: ...   # (error estimates, queue estimate) from the monitor
    def estimate(self, job: Job, now: int, opt_latency_s: float) -> OptionEstimate | None: ...        # None if a hard check fails (§7.4)
    def commit(self, job: Job, start: float, noise_seed: int) -> ExecutionRecord: ...                 # occupies the earliest free slot, draws realised outcome
class WorkloadGenerator:
    def __init__(self, scenario: ScenarioConfig, rng: np.random.Generator): ...
    def sample_jobs(self, tick: int) -> list[Job]: ...                                   # used by generate_trace(); replay uses the stored list

@dataclass(frozen=True)
class SystemSpec:
    name: str                                                         # "S1".."S7", "S3b", "S5b", "S6g", baseline ids
    orchestrator: Literal["heuristic", "ppo", "ppo_masked"]
    route_forced: Literal["classical", "quantum_first"] | None = None
    controller_mode: Literal["fixed_hea", "fixed_hea_onehot", "ddqn", "e1_warm"] | None = None
    budget_level_fixed: int | None = None
    feedback: bool = True; quality_guard_tau: float | None = None
    ppo_checkpoint: str | None = None; ddqn_checkpoint: str | None = None

@dataclass(frozen=True)
class BackendObs:  free_slots_frac: float; f_ref_est: float; f_sigma: float; available: bool; queue_est: float; queue_sigma: float; price_est: float; exec_ref: float; energy_ref: float; provisioned: bool
@dataclass(frozen=True)
class WorkloadObs: queue_len: int; mean_n_qubits: float; mean_slack: float; mean_budget: float; mean_f_min: float; mean_priority: float; arrival_rate_ema: float; urgent_fraction: float
@dataclass(frozen=True)
class ContextObs:  t_frac: float; price_trend: float; backlog_age: float; sla_viol_ema: float; util_ema: float; deferral_ema: float

# Extension and study metric rows
@dataclass
class E3Metrics:   hypervolume: float; nash_product: float; provider_profit: float; viol_rate: float; client_cost_net: float; latency_norm: float; utilisation: float; jain_fairness: float; solver_calls: int; used_fallback: bool
@dataclass
class AdaptivityRow:  topology: str; p2q: float; controller: str; n_entanglers: int; n_2q: int; depth: int; entangler_density: float; init_choice: str; mask_limited_frac: float; p_alloc_feas: float; norm_gap: float
```

---

## 15. Training and deployment workflow

### 15.1 End-to-end workflow

```text
W0  Phase 0: environment verification, timing/memory calibration            → ENV_REPORT.md, calibration.json
W1  Generate splits and traces (train / val / test / OOD-workload / OOD-topology) → data/traces/*, splits manifest
W2  Train DDQN on the Track-A generator (device/noise randomisation)         → models/ddqn/<run>/
W3  Collect REAL solver outcomes (VQE with each controller, all budget levels) → data/solver_dataset/
W4  Fit + audit the performance surrogate (§15.2)                            → models/surrogate/<run>/, audit report
W5  Train PPO per system (S2, S5, S6, S7) via Mode R or Mode H (§15.3)       → models/ppo/<system>/<run>/
W6  Validate on validation traces in REAL solver mode; select checkpoints    → manifests with `selected: true`
W7  Freeze configs and ANALYSIS_PLAN.md; unlock the test split (`--final`); run all systems → results/<run_id>/
```

The test split and both OOD splits are read **once**, in W7, after checkpoints, hyper-parameters and the analysis plan are frozen (the runner refuses test traces without `--final` and records the freeze hash).

### 15.2 Solver-performance surrogate (replaces V1's `ProfiledQuantumSolver`)

**Why V1's design was rejected.** V1 conditioned only on qubit-count bin and budget level and *built* each outcome by perturbing the CP-SAT optimum until a sampled gap was matched. That (a) ignores instance structure, noise, ansatz and device (so PPO's budget/route choices could learn artefacts of the binning), (b) injects oracle-shaped allocations into training, and (c) has no uncertainty or drift handling. V2 uses a learned, uncertainty-aware model of *performance statistics* that is validated against real solver runs, and treats oracle-derived allocations as environment-privileged.

**Data (real VQE only).** `scripts/make_solver_dataset.py` runs the *real* `solve_round(route="quantum_first", mode="real")` on instances drawn from the Track-A generator **and** from instances logged by real-solver simulator episodes (so the surrogate sees PPO-relevant structure), for every `(controller ∈ {ddqn, fixed_hea, fixed_hea_onehot, e1_warm if enabled}, budget level, optimiser-device spec)`. Records follow `SolverOutcomeRecord` (§14.10); target size ≥ 3,000 records per controller *(measure; scale to the time budget)*.

**Observable features (`F = 33`, all available at decision time):** `n_qubits/14, N_w/4, mean options per job, J-density, mean|h|, std|h|, mean|J|, max|J|` (each divided by `s = max(|h|,|J|)`), `std(cost)/mean(cost), A/c_max, B/c_max, capacity tightness, slack bits, (e_ub−e_lb)/(N·c_max), greedy objective/(N·c_max)`, budget-level one-hot (3), controller one-hot (4), device topology one-hot (5), `p1q·1e3, p2q·1e2, p_ro·1e2`, predicted circuit fidelity `λ̂` of a reference circuit at `max_gates`, preset one-hot (4). **No oracle quantity is a feature.**

**Targets (labels).** `y_feasible ∈ {0,1}` (a feasible candidate was sampled); `y_gap = log(norm_gap + 1e-3)` given feasible — a **label produced with the oracle** (offline, evaluation-quality information, never an input); `y_latency = log(modelled optimiser latency)`.

**Model.** Deep ensemble of 5 MLPs (`33→128→128`), three heads: Bernoulli logit (feasibility), Gaussian `(μ, log σ²)` for `y_gap | feasible`, Gaussian for `y_latency`. Predictive uncertainty = mean aleatoric variance + ensemble (epistemic) variance. Trained with NLL, weight decay 1e-4, early stopping on validation NLL.

**Validation on held-out solver instances (grouped splits).** Records are split by `group_id` (instance generator seed × trace config) so no instance or scenario configuration appears in two sets; an additional **OOD** set uses unseen device topologies/noise (`heavy_hex_like`, `p2q = 5e-2`) and unseen job mixes. Reported (and stored as `audit.json`): coverage of nominal 80%/95% intervals, expected calibration error and reliability curve for feasibility, Brier score, NLL, MAE of the gap on `log` and raw scale, PIT histogram, and the same on the OOD set. **Pre-registered acceptance thresholds** (revisable only by an ADR before the test unlock): in-distribution 80% interval coverage ∈ [0.70, 0.90]; feasibility ECE ≤ 0.08; OOD results are reported but not required to pass — OOD inputs MUST be flagged by the shift detector in ≥ 80% of cases (otherwise the detector is judged ineffective).

**Distribution-shift detection and recalibration.** `ShiftDetector` flags an input if its 5-NN distance in the standardised feature space exceeds the training 95th percentile **or** the ensemble epistemic standard deviation exceeds its validation 95th percentile. In Mode H training, flagged steps run the **real** solver instead (rate-limited to ≤ 5% of steps) and the record is appended to the pool; `Recalibrator` refits when ≥ 500 new real records exist or rolling interval coverage drops below 0.7, re-running the audit before the new surrogate replaces the old one.

**Outcome realisation in surrogate mode (environment-side, privileged).** For a quantum-route step the environment samples `(feasible, norm_gap, latency)` from the surrogate. If `feasible = 0` the step takes the real fallback path (CP-SAT, reason `SURROGATE_REJECT`). Otherwise it produces an allocation whose objective matches `oracle + norm_gap·N·c_max` by searching feasible neighbours of the CP-SAT solution (as in V1). The oracle/CP-SAT solution is therefore used **inside the environment only**; the policy never receives it, its objective, or the sampled gap, only the realised consequences (costs, delays, violations) and the telemetry channels it would observe in deployment. Known residual risk: a policy can exploit *surrogate error* (regions where predicted gaps are optimistic). Mitigations: (i) pessimistic sampling — draw the gap from the upper 80% quantile with probability 0.5; (ii) the mandatory real-mode validation of every checkpoint; (iii) a *sim-to-real gap report* (`study_surrogate_validity.py`): mean joint reward, route/budget usage and violation rates of the selected policy in surrogate mode vs real mode on validation traces.

**Hard rules.** Surrogate results are never reported as evidence about quantum-solver quality; rows with `solver_mode = "surrogate"` are excluded from every table and plot (§17.5); real-VQE evaluation is mandatory for every reported number; a checkpoint whose validation real-mode mean joint reward is more than 10% below its surrogate-mode value (pre-registered) is **rejected** and training continues in Mode R fine-tuning.

### 15.3 PPO training modes and the decision rule

* **Mode R (real in the loop):** every quantum-route step runs the real solver (FastSim engine, ideal-mode objective, budget level chosen by the policy).
* **Mode H (hybrid):** surrogate-mode pre-training for `0.8·T` steps, then real-mode fine-tuning for `0.2·T` steps, then validation in real mode.
* **Decision rule (Phase 7, measured):** measure the mean wall-clock per training step of Mode R on a policy mixture (random policy over the action space) using `calibration.json`. If `mean_step_s ≤ T_budget_s/steps` with `T_budget_s = 3 h` for the profile's PPO steps → **Mode R** is primary. Otherwise use **Mode H** and report that Mode R was infeasible; never silently reduce the real-mode share below 20% or the number of validation episodes.
* PPO policies for S2 (classical solver inside) need no surrogate. Systems S5/S6/S7 are trained with their own solver stack in the loop.

### 15.4 DDQN training workflow

Instances come from `instance_factory` (Track-A generator) with disjoint seed streams: train / validation / test / OOD-topology (held-out device specs). Domain randomisation over optimiser devices (§6.3). Training logs the validation `norm_gap`, `p_alloc_feas`, construction cost and reward every 100 episodes; the checkpoint with the best validation `q̂`-adjusted return is selected before any test access. `R_priv` runs are labelled `privileged_reward=true`.

### 15.5 Versioning, checkpoints, determinism, resumability

* **Manifest** (`models/<agent>/<run_id>/manifest.json`): `agent, system, git_hash, config_hash, plan_version, seed, train_seed, solver_mode, observation_mode, privileged_reward, trace_set_hash, torch/numpy/pennylane versions, steps/episodes, validation metrics, selected(bool)`.
* **Resumable training:** SB3 PPO checkpoints every 10k steps (model + optimiser state + `VecNormalize` stats if used + RNG states); DDQN saves weights, target, optimiser, replay buffer and RNG states every 100 episodes; `--resume` continues from the latest manifest; `tests/integration/test_resume.py` interrupts and resumes training and asserts the resumed loss/return trace matches an uninterrupted run for the same seed over the overlapping window (tolerance 1e-6 on losses with `torch.use_deterministic_algorithms(True)`).
* **Determinism:** all randomness derived from `SeedSequence([seed, stream...])`; `tests/integration/test_determinism.py` runs the same system twice on the same trace and asserts identical `EpisodeMetrics` (exact for classical systems, tolerance 1e-9 for learned ones).

### 15.6 Deployment loop (system S6 in operation)

`RAQOOrchestrator.run_episode` executes §6.5 each tick. After each tick it (1) logs the transition and `RoundSolution` to the experience store; (2) updates telemetry EMAs; (3) evaluates retraining triggers (§6.6) and surrogate drift; (4) never updates agent weights online in the baseline (retraining is an offline job that passes the validation gate before replacing a checkpoint; rollback = reload the previous `selected` checkpoint). Online learning is out of scope.


---

## 16. Experimental design

### 16.1 Splits, configurations and seed streams (no leakage)

A **scenario configuration** is a parameter draw from a scenario family (§7.3): arrival-rate level, burst/degradation/outage/price-shock timing and magnitude, job-mix parameters, backend catalogue perturbation. **Splits partition configurations, not just seeds.**

| Split | Purpose | Allowed uses |
|---|---|---|
| `train` | train PPO/DDQN/surrogate | gradient updates, replay, surrogate data |
| `val` | hyper-parameter and checkpoint selection, surrogate audit, weight/penalty sensitivity | anything except final reporting |
| `test` | final in-distribution results | once, after freeze (`--final`) |
| `ood_workload` | unseen workload distributions: heavy-tailed durations, shifted job mix (more large circuits), different arrival process (e.g. Markov-modulated), tighter deadlines | once, after freeze |
| `ood_topology` | unseen backend catalogues (3–6 backends, parameters outside the training ranges, different topologies) and unseen optimiser-device topologies/noise | once, after freeze |

Rules: (i) parameter draws for different splits come from **disjoint** value ranges or disjoint seed streams as specified in `configs/splits.yaml`; the OOD splits draw from ranges *outside* the training ranges; (ii) `eval/splits.py` computes a hash of each configuration and the unit test `test_no_config_leakage` asserts pairwise disjointness and that no trace seed repeats across splits; (iii) all systems replay the **same** `ScenarioTrace` (paired design, common random numbers for execution noise); (iv) the test/OOD splits are unreadable without `--final`.

**Profiles** (`configs/profiles/*.yaml`):

| Profile | configs per family (train / val / test / ood_w / ood_t) | eval seeds per config | training seeds per learned method | DDQN episodes | PPO steps | Track-A instances per class |
|---|---|---|---|---|---|---|
| `smoke` | 2 / 1 / 1 / 1 / 1 | 1 | 1 | 100 | 2,000 | 10 |
| `standard` | 12 / 4 / 4 / 3 / 3 | 2 | 3 | 3,000 | 100,000 *(measure)* | 100 |
| `full` | 40 / 10 / 12 / 8 / 8 | 5 | 5 | 8,000 | 300,000 *(measure)* | 300 |

Six families → `standard` test traces per system = 6 × 4 × 2 = **48**, OOD = 6 × (3 + 3) × 2 = **72**. Per-family subsets (8 traces) are descriptive only; inference is pooled over families with family as a blocking factor in the paired analysis. The plan states openly that `standard` has limited power; confidence intervals, not only p-values, are the primary reporting device.

### 16.2 Track A — solver-level benchmark (static instances, no simulator dynamics)

**Instance classes** (`instance_factory`, disjoint seeds per split): `A1_tiny` (n ≈ 9, pairwise-exact capacity), `A2_small` (n = 12), `A3_max` (n = 14), `A4_slack` (binding capacity requiring slack bits, n ≤ 14), `A5_tight` (capacity so tight that DEFER is needed). Each instance is solved by brute force (oracle, **evaluation only**) and CP-SAT.

**Methods and budgets:** `brute_force`, `cpsat_window`, `greedy`, `local_search`, `random_sampling_1x`, `random_sampling_10x`, `qaoa_p1/p2/p3` (x mixer; `qaoa_xy_p1/p2` optional), `vqe_fixed_hea_L2/L3`, `vqe_fixed_hea_onehot_L2/L3`, `vqe_ddqn` and its ablations (`no_mask`, `onehot_only`, `no_feas_reward`, `R_priv`), E1 arms when enabled. **Budget matching:** each VQE/QAOA method receives the same `max_evals` (all evaluations), `max_gates` and `shots_final` per budget level 0/1/2; classical methods receive CPU-time limits of the same order as the *modelled* VQE latency **and** a separate "unlimited" reference so a reader sees both the matched and the best classical result. Methods are run under `noise_level ∈ {0, 1}` on the optimiser device (Level 1 for the noise studies).

**Measured per (instance, method, seed):** `SolverMetrics` (§14.12): feasible candidate found, `norm_gap`, gap vs greedy, `p_alloc_feas`, `p_qubo_consistent`, expected normalised energy, evaluations, shots, depth, `n_1q`, `n_2q`, modelled latency, laptop wall time, fallback reason, convergence flags.

### 16.3 Track B — orchestration-level benchmark (simulator, paired traces)

Systems: S1–S7 (§10.4) plus reference baselines. Each learned system is trained with `train_seeds` seeds; each trace is replayed with every training seed's policy and the per-trace metric is the **mean over training seeds** (unit of analysis = trace); between-training-seed variability is reported separately (min/median/max). Metrics: `EpisodeMetrics` (§14.12). All systems run with `solver_mode = "real"` and the benchmark oracle disabled in the *decision path* (oracle objectives are computed for metrics only, in a separate evaluation pass after decisions are made).

### 16.4 Window/oracle reference runs

`cpsat_window` (same window) and `cpsat_full_queue` (no cap) are reported next to every VQE-based system to separate three effects: (i) cost of the 14-qubit window, (ii) cost of quantum-route imperfection, (iii) benefit of learned orchestration.

### 16.5 Sensitivity analyses (validation split, then replicated once on test)

| Analysis | Design | Reported |
|---|---|---|
| Objective weights | 30 weight vectors sampled from a Dirichlet over `(α,β,γ,δ,ε,η,ζ)` plus the four presets; each system re-evaluated on validation traces | rank stability (Kendall τ of system rankings), spread of joint reward/profit/SLA, worst-case regret |
| Joint-objective λ | `λ ∈ {0, 0.25, 0.5, 0.75, 1}` | client–provider trade-off curve per system |
| QUBO penalties | `κ_A = κ_B ∈ {1.0, 1.25, 1.5, 2, 4, 8, 16}`; asymmetric `(κ_A, κ_B)` grid on Track A | `p_alloc_feas`, feasible-found rate, `norm_gap`, spectral conditioning ratio `penalty/c_max`; failure of the Lemma's precondition (`κ ≤ 1`) shown as a control |
| Chance thresholds | `τ ∈ {0.1, 0.25, 0.5, 1.0 (off)}` | eligibility rate, violation rate, Brier score |
| Timing constants | `t_eval_model ×{0.25, 1, 4}` | change in the quantum-route benefit |
| Optimiser objective mode | `ideal` vs `shot` (`shots_in_loop = 256`) | convergence, final gap, `p_alloc_feas` |
| Penalty tuner (offline) | `tune_penalties` on Track A (needs oracle) | tuned κ vs default, fraction needing tuning |

### 16.6 Experiment RQ5 — does DDQN adapt its ansatz to noise and connectivity?

Fixed set of 100 held-out Track-A instances (A2/A3 mix). Factorial sweep on the optimiser device: topology ∈ {all_to_all, ring, line, grid, heavy_hex_like (held out)} × `p2q ∈ {0, 1e-3, 5e-3, 2e-2, 5e-2 (held out)}` at `noise_level = 1` (Level 1; Level 2 validation for `n ≤ 8` subset). For each cell and for the DDQN controller **and** for fixed HEA (control), record: number of entanglers, `n_2q`, depth, entangler density `n_2q/|allowed_edges|`, init choice distribution, fraction of mask-limited steps, `p_alloc_feas`, `norm_gap`. **Analysis:** Spearman correlation of `n_2q` with `p2q` per topology (bootstrap CI over instances), mixed comparison of DDQN vs fixed HEA on `norm_gap` per cell, and a permutation test of whether the DDQN's choice distribution differs across cells (chi-square with Holm correction). A null result (no adaptation) is a valid finding and is reported.

### 16.6b Level-1 noise model validation
For `n ≤ 8`: Level-1 vs Level-2 total-variation distance and `p_alloc_feas` difference over the RQ5 grid (as in §14.7), reported as an approximation-error table.

### 16.7 Experiment RQ9 — surrogate validity

(1) Audit metrics on held-out solver instances (§15.2). (2) Shift-detection rate on the OOD set. (3) For each selected PPO policy trained with Mode H: sim-to-real gap (mean joint reward, quantum-route share, budget usage, violation rate) between surrogate-mode and real-mode validation episodes. (4) Ablation: Mode H vs Mode R (if Mode R was feasible within budget) on final real-mode test performance.

### 16.8 Predicted vs realised SLA compliance

Using `TickSummary.brier_terms` (predicted `p_viol` at dispatch vs realised violation): Brier score, reliability curve, and the effect of chance thresholds; also the difference between `sla_pred` and `sla_real` per system and scenario.

### 16.9 End-to-end overhead study

Per round and per episode, the laptop wall-clock breakdown (`instance`, `qubo`, `design`, `vqe`, `decode`, `cpsat`, `simulator`, `agent inference`) and the modelled latency; reported for S1–S7 and Track-A methods. States explicitly that simulated quantum wall-clock is **not** a hardware-speed claim.

### 16.10 Master script: `experiments/run_all_benchmarks.py`

```text
usage: run_all_benchmarks.py --profile {smoke,standard,full} [--final] [--stages S1,S2,...] [--resume]
       [--estimate] [--max-hours H] [--workers W<=4] [--extensions e1,e2,e3] [--seed BASE] [--out results/<run_id>]
```

**Stages (in order; each resumable and cached by `hash(config, seed, method, git_hash)`):**

1. `env` — verify `docs/ENV_REPORT.md` exists and pins match the lock; write `env_info.json`.
2. `traces` — generate/verify traces and split manifest (leakage test).
3. `trackA` — solver benchmark: all methods, classes, budget levels, noise levels, seeds (val first; test only with `--final`).
4. `train` — (skipped if checkpoints with `selected=true` exist) DDQN → real solver dataset → surrogate + audit → PPO per system (Mode R/H) → validation selection.
5. `trackB` — all systems × split × traces × training seeds, `solver_mode="real"`.
6. `sensitivity` — §16.5.
7. `studies` — RQ5 noise adaptivity, surrogate validity, calibration, overhead.
8. `ext` — E1/E2/E3 experiments if enabled.
9. `aggregate` — statistics (§17), tables, plots, `wins_losses.csv`, `summary.json`, manifest with hashes.

`--estimate` prints projected runtime per stage from `calibration.json` and exits non-zero if the total exceeds `--max-hours` (default 12 for `standard`). Without `--final` only `train`/`val` splits are read; the master script never touches test data otherwise.

**Output layout (`results/<run_id>/`):**

```text
config_snapshot.yaml  env_info.json  manifest.json (git hash, config hash, trace-set hash, freeze hash, versions)
raw/track_a_instances.csv.gz        # SolverMetrics rows (real mode only)
raw/track_b_episodes.csv.gz         # EpisodeMetrics rows
raw/track_b_rounds.csv.gz           # RoundSolution rows (real mode only)
raw/surrogate_mode_rounds.csv.gz    # training-only rows; EXCLUDED from all aggregation
raw/sensitivity_*.csv.gz
summary/summary.json                # per (system|method, split, metric): n, mean, sd, 95% CI (bootstrap), median, IQR
summary/statistics.csv              # pre-registered comparisons: test, statistic, p, p_holm, reject, effect sizes + CIs, family id
summary/wins_losses.csv             # every pre-registered comparison with direction, INCLUDING those where Q-RAPID is worse or equal
tables/*.csv and tables/*.tex       # publication tables (mean ± sd [95% CI])
plots/*.png (300 dpi) and *.pdf
studies/{noise_adaptivity,surrogate_validity,calibration,overhead}/
```

**Plots (all produced by `metrics/plots.py`, saved as PNG at 300 dpi and PDF):** P01 learning curves (PPO/DDQN, validation); P02 Track-A feasible-found rate by method (CI); P03 `norm_gap` distributions; P04 gap vs evaluation budget; P05 `p_alloc_feas` vs `n_2q`/depth; P06 fallback frequency by reason; P07 Track-B joint reward by system × family (paired CI); P08 client–provider scatter (SLA/cost vs profit); P09 forest plot of paired effects with Holm marks; P10 ablation bars; P11 weight-sensitivity rank-stability heatmap; P12 penalty-κ sensitivity; P13 noise/connectivity adaptivity (RQ5); P14 surrogate calibration and shift detection; P15 predicted-vs-realised SLA reliability; P16 overhead breakdown; P17 OOD generalisation bars; P18–P20 E1/E2/E3 figures (when enabled).


---

## 17. Ablation and statistical methodology

### 17.1 Ablations (each is a named `SystemSpec`/`Config` variant, run on the same traces)

| Ablation | Definition |
|---|---|
| `-PPO` | S4 (fixed orchestration) vs S6 |
| `-DDQN` | S5 vs S6 |
| `-VQE` | S2 vs S6 (classical solver, same orchestration class) |
| `-feedback` | S7 vs S6; plus diagnostic S7a |
| `-hardware-mask` | DDQN/fixed ansatz allowed all-to-all entanglers on a restricted device (constraint violation is simulated by routing overhead, counted in `n_2q`) |
| `-SLA terms` | ε = 0, `w_s = 0`, chance constraints off |
| `-joint objective` | `λ = 1` (provider only) and `λ = 0` (client only) |
| `-one-hot init` | `hadamard` init for the same DDQN |
| `-chance constraints` | `τ = 1` (eligibility without uncertainty) |
| `-uncertainty features` | σ channels zeroed in PPO observations |
| `-telemetry` | solver-telemetry block zeroed |
| `R_priv` | DDQN trained with the privileged reward (flagged) |
| E1/E2/E3 | extension on/off as in §11 |

### 17.2 Fair comparison rules

1. Identical traces, eligibility rules, window rules and RNG streams for execution noise.
2. VQE-family methods: identical `max_evals` (total, DDQN construction included), `max_gates`, `shots_final`, device spec and noise level.
3. Classical methods are reported at a time limit comparable to the modelled quantum latency **and** at an unrestricted setting.
4. No method is tuned on the test or OOD splits; every method with tunable parameters receives the same validation-tuning budget (documented in `ANALYSIS_PLAN.md`).
5. Baselines are not weakened: CP-SAT uses the full 1 s default, greedy and local search use their documented iteration limits, QAOA uses the same optimiser (COBYLA) and evaluation budget.

### 17.3 Pre-registered analysis (`docs/ANALYSIS_PLAN.md`, written and hashed before `--final`)

* **Primary endpoint (Track B):** mean joint reward per trace; secondary: SLA-real rate, signed provider profit, client net cost, latency, utilisation. **Primary endpoint (Track A):** feasible-found rate, then `norm_gap` among feasible; secondary: evaluations, depth, `n_2q`, modelled latency.
* **Pre-registered comparison families** (Holm–Bonferroni within each family, α = 0.05): **F-orch** (joint reward, test): S2–S1, S5–S3, S6–S4, S6–S2, S6–S5, S6–S7, S6–S1 (7); **F-solver** (Track A, `A2`+`A3`, budget level 1): `vqe_ddqn` vs `vqe_fixed_hea_L2`, `vqe_fixed_hea_onehot_L2`, `qaoa_p2`, `random_sampling_10x`, `greedy`, `local_search`, `cpsat_window` (7); further families for OOD, secondary endpoints and each extension.
* **Tests and effect sizes (paired, on traces or instances):** two-sided Wilcoxon signed-rank test; paired Cliff's δ; Hodges–Lehmann median shift with bootstrap CI; Cohen's `d_z` for reference; proportions (feasible rate, SLA rate) with paired McNemar tests when binary per instance, and Wilson intervals otherwise.
* **Intervals:** 95% percentile-bootstrap (10,000 resamples over traces or instances) for means, medians and paired differences; report mean ± SD and the CI.
* **Practical significance:** pre-registered smallest effect of interest: 2% relative joint-reward change; a statistically significant effect smaller than this is labelled "negligible".
* **Training-seed variability (pseudo-replication guard):** inference treats traces as the replicate; learned methods are first averaged over training seeds within each trace; additionally the analysis is repeated per training seed and the min/median/max are reported. Claims require the sign to agree across ≥ 2/3 of training seeds.
* **Negative results:** `wins_losses.csv` lists every pre-registered comparison with direction and magnitude. The paper text MUST report comparisons where Q-RAPID/RAQO is worse than or equal to a classical or fixed baseline, and the conditions (scenario family, window effect, overhead) associated with them.

### 17.4 Advantage-claim criteria

An "advantage" statement about the quantum route is permitted **only if** (a) the comparison is budget-matched in circuit evaluations and in modelled latency against the strongest classical method run at a comparable limit; (b) the effect survives Holm correction and exceeds the smallest effect of interest; (c) scaling with `n` is shown over the available range (≤ 14 qubits); and (d) overheads (design, decoding, fallback share) are included. Because the optimiser is classically simulated, laptop wall-clock is never used as speed evidence. In all other cases the paper uses descriptive wording ("comparable", "lower feasibility", "higher overhead").

### 17.5 Reporting hygiene (enforced in `aggregate_and_plot.py`)

Aggregation MUST fail (non-zero exit) if any aggregated row has `solver_mode = "surrogate"`, `privileged_reward = 1` without an explicit `--include-privileged-ablation` flag (and then only in the ablation table, labelled), `observation_mode = "exact_sim"` for an agent input, or a split not unlocked.


---

## 18. Threats to validity

(Copied into `docs/THREATS_TO_VALIDITY.md` in Phase 1 and updated in every phase; each entry names the mitigation and the experiment that measures it.)

### 18.1 Construct validity

1. **Synthetic backends and noise.** All parameters are synthetic (§8.1). *Mitigation:* provenance labels; sensitivity sweeps over noise, price and queue parameters; no hardware claims.
2. **Simplified fidelity and routing models.** Product-of-survival fidelity and a routing-overhead proxy replace transpilation. *Mitigation:* declared in §8.4; relative comparisons only.
3. **Global-depolarising optimiser noise (Level 1).** May not rank ansatzes as real hardware would. *Mitigation:* Level-2 validation for `n ≤ 8` and reported error (§16.6b); noise-adaptivity claims are conditional on the model.
4. **Modelled optimiser latency.** Derived from synthetic constants, not hardware. *Mitigation:* ×0.25/×1/×4 sensitivity; laptop wall-clock reported separately and never as speed evidence.
5. **Ideal-mode VQE objective.** Analytic energies are not what a QPU provides. *Mitigation:* `shot` mode sensitivity; final sampling always uses finite shots; DDQN uses shot estimates.

### 18.2 Internal validity

6. **Oracle/privileged information.** Oracle optima (brute force/CP-SAT) are used for evaluation labels, metrics and environment-side construction of surrogate outcomes (§15.2) — never as agent inputs. *Mitigation:* `ObservableState` as sole observation input; invariance tests; static/runtime leak audit; `R_priv` flagged and excluded from online use and from main tables.
7. **Surrogate fidelity.** A policy may exploit surrogate error. *Mitigation:* real VQE for all reported numbers; uncertainty-aware pessimistic sampling; shift detection; recalibration; real-mode validation with a rejection threshold; sim-to-real gap report.
8. **Hyper-parameter tuning.** Done on validation only; test touched once after a hashed freeze.
9. **Penalty and weight choices.** Defaults (`κ = 2`, presets) are hand-set; the feasible-optimum Lemma holds only for the pairwise-capacity mode. *Mitigation:* sensitivity analyses; slack mode verified by brute force; offline tuner never used online.
10. **Eligibility pruning (≤ 3 options per job) and windowing (≤ 4 jobs).** Change the problem. *Mitigation:* pruning/skip rates logged; `cpsat_window` and `cpsat_full_queue` references.
11. **Independence assumption in `p_viol`.** *Mitigation:* Brier score and reliability curves (§16.8).

### 18.3 External validity

12. **Instance size ≤ 14 qubits** and a four-backend catalogue; results do not extrapolate to production scale. The OOD-topology split probes 3–6 backends only.
13. **Single simulator family.** Findings apply to this simulator's dynamics.
14. **Classical simulation of quantum circuits.** No claim about quantum hardware performance or scaling beyond the simulated range.

### 18.4 Statistical conclusion validity

15. **Limited number of configurations per split** (`standard`: 48 test traces) ⇒ limited power; per-family inference is descriptive. *Mitigation:* paired design, bootstrap CIs, effect sizes, pre-registered smallest effect of interest, Holm correction; `full` profile for the final paper if the time budget allows.
16. **Pseudo-replication across training seeds.** *Mitigation:* trace-level unit of analysis, per-training-seed replication, sign-agreement rule (§17.3).
17. **Multiple comparisons.** Pre-registered families with Holm–Bonferroni; exploratory results labelled exploratory.
18. **Non-determinism sources** (BLAS threading, CP-SAT multi-threading). *Mitigation:* single-threaded CP-SAT in benchmarks, deterministic torch settings, determinism integration test.


---

## 19. Phase-by-phase implementation plan

### 19.1 Phases, deliverables, review checkpoints

| Phase | Deliverables | Design review **before coding** | Milestone |
|---|---|---|---|
| **0** Environment verification & calibration | verified env, `ENV_REPORT.md`, `requirements.lock`, `calibration.json` (timing, memory factors, `S_P`, `λ_base` seeds) | — | |
| **1** Core scaffolding | constants, errors, runtime, config, types (incl. `ObservableState`), seeding, manifest, ADR/deviation/review templates, `THREATS_TO_VALIDITY.md` seed | — | |
| **2** Simulator, noise, traces, splits, baseline schedulers | `envs/*`, `traces.py`, `eval/splits.py`, `fcfs/round_robin/best_fit/min_min`, `HeuristicOrchestrator` | — | |
| **3** Allocation model, QUBO, Ising | `allocation/*`, `quantum/qubo.py`, `ising.py`, golden tests | **R1** (QUBO/Ising) | |
| **4** Classical solvers, fallback (classical branches), S1, statistics | `solvers/*`, `metrics/stats.py`, `pareto.py`, Track-B runner for classical systems | — | **M1: classical baseline system complete** |
| **5** Quantum simulation and VQE/QAOA | engines, resources, VQE, QAOA, sampling/decoder, Track-A harness | **R2** (quantum simulation & VQE) | |
| **6** DDQN | `circuit_env`, `ddqn`, `circuit_controller`, rewards, training script | **R3** (DDQN) | |
| **7** Surrogate and PPO | solver dataset, surrogate + audit, shift detection, `qaas_env`, PPO training (Mode R/H), leak audit | **R4** (PPO and surrogate) | |
| **8** Full RAQO integration | `SystemSpec` S1–S7, orchestrator, telemetry, feedback mask, complete fallback logic, integration tests | **R5** (RAQO integration) | |
| **9** API, dashboard, tracking | FastAPI, DB, Streamlit, MLflow integration | — | |
| **10** Evaluation | `run_all_benchmarks.py`, analysis plan, studies, plots, validation runs → freeze → `--final` | **R6** (experimental evaluation) | **M2: baseline prototype complete** |
| **11** Extensions (optional) | 11a E1, 11b E2, 11c E3, each with its own experiments | **R7** per extension | **M3** |
| **12** Release | reproducibility package, final docs, clean-clone smoke run | — | |

### 19.2 Design-review protocol (mandatory pause points)

For each review `R#` the agent writes `docs/reviews/R#_<topic>.md` **before** implementing the chapter and then **stops and requests human sign-off**. The file MUST contain:

1. **Scope** — modules and plan sections covered.
2. **Mathematical correctness** — every equation in scope re-derived independently by the agent, golden/test vectors listed, discrepancies with the plan marked.
3. **Interface consistency** — signatures, shapes, dtypes and constants compared with §14; any change proposed as an ADR.
4. **Computational cost** — expected evaluations, memory (§5.9 model) and wall-clock from `calibration.json`; whether the phase fits the laptop budget.
5. **Reproducibility** — seeds, determinism, resumability, versioned artefacts.
6. **Scientific validity** — oracle/privileged-information use, leakage risks, claims that the phase's outputs can and cannot support.
7. **Open risks and decision** — `Decision: PROCEED | REVISE`, `Reviewer:`, `Date:`. Coding starts only after a human sets `PROCEED`.

Review-specific mandatory items — **R1:** penalty Lemma re-proved, slack encoding exhaustively tested, bit-order and spin convention demonstrated; **R2:** memory model measured, QAOA accounting hand-checked, shot vs ideal modes defined; **R3:** action-table layout, mask completeness, reward telescoping, observability audit; **R4:** information-availability matrix (§6.1) verified against the code design, surrogate audit protocol and thresholds fixed, Mode R/H rule; **R5:** per-system wiring table (S1–S7), fallback branch map, feedback-mask semantics; **R6:** `ANALYSIS_PLAN.md` draft, split rules, power/compute estimate, plot and table list; **R7:** extension hooks, control arms, compute multiplier.

### 19.3 Governance, records and commits

* **Technical decision records:** any algorithmic change, pin change, threshold change or contract change → `docs/adr/ADR-XXXX-<slug>.md` (Appendix A) in the same commit.
* **Deviation log:** `docs/DEVIATIONS.md` records every departure from this plan (plan section, what changed, why, impact on results/claims, approver). A phase gate is not "green" if an unrecorded deviation exists (checked by `scripts/verify_no_leakage.py --deviations`).
* **Commits:** one commit per green gate, message `phase-N: <summary>`, tag `gate-N-green`; the commit includes updated docs and the configuration snapshot hash.
* **Reproducibility records:** every run writes `config_snapshot.yaml`, `manifest.json`, `env_info.json`; every model has a `manifest.json` (§15.5).
* **Contract changes:** logged in `docs/CONTRACT_CHANGES.md`; V2 signatures are the baseline.


---

## 20. Acceptance tests and quality gates

Gate `N` = `make gate-N` = all tests marked `gateN` pass. **Hard** assertions block progress; **soft** ones (marked *soft*) write a line to `docs/FINDINGS.md` and do not block. Thresholds marked † are calibration targets; if the measured value is outside the range, the agent adjusts the generator parameter, records an ADR, and re-runs (it never edits the target silently). All random tests use fixed seeds.

**Gate 0 — environment** (`test_phase0_env.py`): `pip check` clean; platform arch `arm64`; Python 3.12; all imports; PennyLane `default.qubit` probabilities sum to 1 within 1e-12; SB3 PPO 200-step smoke; CP-SAT toy `OPTIMAL`; `calibration.json` has timing for `n ∈ {6,9,12,14}` on both engines and a measured peak-RSS-vs-estimate comparison for the memory model; `requirements.lock` written.

**Gate 1 — scaffolding** (`test_phase1_types_config.py`): config round-trip and validation errors; `statevector_bytes(14) == 262144`, `statevector_bytes(20) == 16·2²⁰`, `statevector_bytes(30) == 16·2³⁰`; `memory_estimate_bytes` monotone in `n`; `assert_memory_ok(30, …)` raises `QubitBudgetExceeded`; `ObservableState` has exactly the whitelisted fields (introspection test) and no field named like a hidden/oracle quantity; seeding streams independent (correlation of two streams < 0.05 over 10⁵ draws); manifests hash-stable.

**Gate 2 — simulator** (`test_phase2_simulator.py`): trace round-trip with hash verification; two different policies on the same trace see byte-identical exogenous events (arrivals, outages, prices); determinism (same trace and policy ⇒ identical `TickSummary` stream); job conservation `arrived = completed + expired + queued + executing` at every tick; fidelity formula vs hand-computed values for 3 jobs × 2 backends (tolerance 1e-12); OU drift stays positive, recalibration sawtooth resets the process; outage blocks eligibility; chance-constraint eligibility monotone in σ; calibration † FCFS utilisation of provisioned backends in `steady` ∈ [0.6, 0.8] and fraction of arrivals with ≥ 1 eligible option ∈ [0.7, 0.95]; baseline schedulers never exceed capacity; split-leakage test (config hashes disjoint across splits, seeds disjoint); observation/hidden-state separation test.

**Gate 3 — allocation, QUBO, Ising** (`test_phase3_allocation_qubo_ising.py`): the complete suite of §9.3–9.4 (G-A…G-D; reference-implementation equality; all-basis-state checks; 500-instance exact comparison with CP-SAT and brute force; penalty-Lemma test for `κ ∈ {1.5, 2, 4, 8}`; slack-mode outcomes recorded; Ising equivalence on all basis states of 200 instances; sign-convention negative test); window property test — for 1,000 random queues `qubit_count(window) ≤ cap` **including slack bits**; `capacity_pairwise_is_exact` equals an independent brute-force check on 500 random capacity configurations; cost tests (signed profit penalised; no `V̂` term; `defer_cost ≥ 1`).

**Gate 4 — classical solvers and M1** (`test_phase4_classical_solvers.py`): CP-SAT optimum == brute-force optimum within 1e-9 on 500 instances; CP-SAT status mapping; forced timeout (`time_limit_s = 1e-4`) takes the greedy path; greedy is feasible whenever `allow_defer`; local search never worse than its starting point; `defer_all` path; fallback classical-route branches; `cpsat_full_queue` objective ≤ `cpsat_window` objective on the same queue; S1 and all scheduling baselines complete `smoke` traces and emit all `EpisodeMetrics` columns; statistics unit tests (bootstrap CI covers the true mean in ≥ 93% of 500 simulated experiments; Wilcoxon matches `scipy`; Holm matches a hand example; hypervolume equals brute-force on random sets, `d ≤ 5`; Jain index known values). **M1 acceptance:** `make smoke` for classical systems produces the CSV/JSON/plot set without quantum code.

**Gate 5 — quantum simulation, VQE, QAOA** (`test_phase5_quantum_engines_vqe.py`): `FastSimEngine` ↔ `PennyLaneEngine` parity < 1e-9 on 100 random circuits for `n ∈ {4, 8, 12}`; `probs` sum to 1 within 1e-12; Level-1 noise reduces to ideal when `p = 0` and is a valid distribution; Level-1 vs Level-2 discrepancy **recorded** (no threshold); `initial_state` normalised; **`onehot_w` initial state has `Σ p = 1` on states satisfying all one-hot constraints, and on a capacity-binding instance `p_alloc_feas < 1` for the initial state** (documents that one-hot ≠ full feasibility); VQE: `energy_trace` non-increasing, `best_energy ≥ min(e_diag) − 1e-9` (variational bound), `n_evals ≤ max_evals`, `p_alloc_feas` equals the mask-weighted probability, `p_qubo_consistent ≤ p_alloc_feas`, termination flags correct for each stopping rule, finite-shot sampling reproducible given the RNG; QAOA: `γ = β = 0` gives uniform probabilities and energy `mean(e_diag)`, `qaoa_gate_counts` hand-checked on a 3-qubit/2-edge Hamiltonian (`ideal_n_2q = 4p`), routing swaps zero on all-to-all and positive on a line for a non-adjacent pair; `xy` mixer preserves each group's Hamming weight (probability mass on weight ≠ 1 stays 0 from `onehot_w`); Track-A harness produces rows for all fixed methods and respects the budget-matching rule; *soft*: measured peak RSS ≤ 1.25 × estimate + baseline at `n = 14`; *soft*: evaluation-time calibration within 2× of the plan's order-of-magnitude estimates.

**Gate 6 — DDQN** (`test_phase6_ddqn.py`): action-table index layout equals §14.7 for `n ∈ {6, 9, 12, 14}`; table size ≤ 256; mask rules (init-first; `STOP` only after a parametrised gate; entanglers only on `interaction ∩ device` edges; no duplicate entangler; length cap); at least one legal action in every reachable state (randomised walk of 10⁴ steps); environment determinism; **state is built from shot estimates** (difference to exact quantities consistent with binomial noise; identical shots ⇒ identical state); **oracle-invariance test** (two environments identical except for oracle information produce identical states and identical `R_obs`); reward telescoping test (sum of difference-form shaping terms equals final minus initial values); Double-DQN target equals a hand-computed value on a constructed transition; target-network sync; replay buffer sampling; 100-episode training smoke with finite loss; `R_priv` runs carry `privileged_reward=true`; *soft*: validation `q̂` of the trained controller ≥ random-legal-policy and ≥ fixed HEA (recorded either way).

**Gate 7 — surrogate and PPO** (`test_phase7_ppo_env_and_profiles.py`): `ppo_observation` invariance to hidden/oracle fields; `gymnasium` and SB3 `check_env` pass; reward tests (signed profit, single violation counting, refund symmetric transfer, clipping bounds); surrogate dataset contains only whitelisted feature names (no oracle fields), grouped splits disjoint; calibration report on a synthetic known-Gaussian generator gives coverage within 0.05 of nominal; shift detector flags ≥ 80% of synthetically shifted inputs and ≤ 10% of in-distribution inputs; `Recalibrator` trigger logic; surrogate-mode rows tagged and excluded by the aggregator (negative test); PPO 2k-step smoke finite; resume test (§15.5); Mode R/H decision rule recorded in `docs/FINDINGS.md` with the measured step time; `scripts/verify_no_leakage.py` passes (observation modules import neither `solvers.cpsat`, `heuristics.brute_force`, nor `surrogate`; `ObservableState` field whitelist).

**Gate 8 — RAQO integration** (`test_phase8_orchestrator_fallback.py`, `integration/`): S1–S7 complete `smoke` traces end-to-end; **every `FallbackReason` is triggered by a dedicated test** (`PPO_CLASSICAL_ONLY`, `QUBIT_CAP` via an artificially small cap, `NO_FEASIBLE_CANDIDATE` via an infeasible-by-construction landscape, `VQE_TIMEOUT` via `time_limit_s=1e-6`, `VQE_EXCEPTION` via an injected failing engine, `QUALITY_GUARD`, `SURROGATE_REJECT`, `CPSAT_FAILED_GREEDY`); `FeedbackMask` zeroes exactly the documented channels; telemetry EMAs update; accounting invariants `profit = revenue − op − prov − refund`, `0 ≤ sla_pred, sla_real ≤ 1`, `Σ violation causes = #violations`; determinism test; all systems respect eligibility rules and capacity; quantum candidate metrics are recorded *before* any fallback merge.

**Gate 9 — API, dashboard, tracking** (`test_phase9_api_dashboard.py`): FastAPI `TestClient` — job submit/validate/status, resources, round run; DB round-trip; Streamlit `AppTest` renders each page against fixture results; an MLflow run is created with config snapshot, manifest and artefacts.

**Gate 10 — evaluation** (`test_phase10_benchmarks.py`): `make smoke` runs all stages with a smoke freeze; test split unreadable without `--final` (negative test); aggregator exits non-zero on surrogate-mode, privileged or exact-observation rows (negative tests); `wins_losses.csv` contains a "loss" row when a fabricated dataset makes a baseline win (guards against cherry-picking); statistics regression test on a fixed synthetic dataset; two identical smoke runs give identical `summary.json` hashes; `--estimate` returns a projection; all 20 plot files and the table set are produced; config-leakage test; the pre-registered comparison list in `ANALYSIS_PLAN.md` equals the list used by the code (hash compare).

**Gate 11 — extensions** (per module): *E1:* warm state normalised (`Σ|φ|² = 1`) and assignment-feasible (mass on one-hot states = 1); `ε` mapping monotone and bounded in `[ε_min, ε_max]`; `CRY(0)` is identity in both engines (parity < 1e-9); LP relaxation objective ≤ CP-SAT optimum; warm-state-destroyed flag raised when CNOT/CZ are used. *E2:* GATv2 permutation equivariance (node permutation permutes outputs; readout invariant) within 1e-6; padding-mask invariance; Q-head scatter equals the canonical action layout; parameter count independent of `N`; SB3 `Dict`-observation smoke. *E3:* pool contains the fallback allocation; Nash selection returns the fallback if no candidate weakly dominates `d` in both players; AASF picks the hand-computed minimiser; linearisation weights match a hand example; hypervolume correct.

**Gate 12 — release** (`test_phase12_release.py`): clean-clone `make setup && make test && make smoke` succeeds; required docs exist and contain no placeholder tokens; deviation log consistent; result manifest hashes verify.

**Cross-cutting tests (run at every gate):** import-graph test (nothing under `core/envs/allocation/quantum/solvers/agents/raqo/baselines` imports `qrapid.extensions`, and Gates 0–10 pass with all extensions disabled); determinism; no global RNG use (static scan); `QUBIT_CAP_HARD` never exceeded (runtime assertion counters); memory ceiling respected; no network access in tests.


---

## 21. Antigravity kickoff

### 21.1 Placement and root `AGENTS.md`

Put this file at the repo root as `Q_RAPID_IMPLEMENTATION_PLAN_V2.md`. Antigravity reads `AGENTS.md`/`GEMINI.md` and `.agents/rules/*.md`; very large rule sets are demoted to on-demand pointers, so keep `AGENTS.md` short and have it point here. Optional: save each phase as a Workflow (`/phase-N`) that references the matching sections instead of copying them (workflows are length-limited).

```markdown
# AGENTS.md — Q-RAPID (read `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` for details)

1. Work strictly in phase order (0 → 12). Do not start phase N+1 until `make gate-N` is green AND any design review required before it is signed off by a human (`Decision: PROCEED` in `docs/reviews/R#_*.md`).
2. Before coding R1–R7 topics, write the review file, then STOP and ask for sign-off. Do not self-approve.
3. Contracts (class names, signatures, shapes, constants) are binding. Any change requires an ADR (`docs/adr/`) and an entry in `docs/CONTRACT_CHANGES.md` in the same commit. Any departure from the plan requires an entry in `docs/DEVIATIONS.md`.
4. Hard limits: Python 3.12, CPU-only torch, ≤ 14 qubits (`QUBIT_CAP_HARD`), ≤ 12 for training loops, MSB-first bit order, x = (1 − Z)/2, float64 physics.
5. Information rules: agents see only `ObservableState` and shot-estimated quantities. Oracle, exact statevector quantities and surrogate outputs MUST NOT reach any agent input. Surrogate-mode rows MUST NOT appear in reported results.
6. Determinism: seeded generators only; no global RNG; every run writes config snapshot + manifest; training is resumable.
7. Honesty: never fabricate, hard-code or tune-to-pass results. Record unexpected measurements in `docs/FINDINGS.md`. Never edit a test to hide a failure — fix the code or file an ADR.
8. Dependency pins are CANDIDATES until Phase 0 passes on this Mac (see plan §12). Do not install packages outside the lock without an ADR.
9. Do not implement extensions E1–E3 before milestone M2 (Phase 10 complete).
10. Commit after each green gate (`phase-N: …`, tag `gate-N-green`). If blocked after 3 attempts, write `docs/BLOCKERS.md` and stop.
```

### 21.2 Kickoff prompt (paste into the agent)

```text
Read Q_RAPID_IMPLEMENTATION_PLAN_V2.md in full once, then re-read §12, §13, §14.1–14.2, §19 and §20. Execute Phase 0 and Phase 1 only:
(1) create the repository skeleton exactly as in §13 (empty modules only where later phases implement them), (2) implement Phase 0 (environment verification, calibration, ENV_REPORT.md, lock) and Phase 1 (core types/config/constants/errors/seeding/manifest/ObservableState, templates for ADR, deviations and reviews, THREATS_TO_VALIDITY.md seed), (3) write the tests listed for Gates 0 and 1, (4) run `make gate-0` then `make gate-1`, fix failures without weakening tests, (5) commit per gate. Report: what passed, measured calibration numbers, any pin changes (with ADRs), and any deviations. Then write docs/reviews/R1_qubo_ising.md for Phase 3 and STOP for human sign-off. Do not write any Phase 2+ code.
```

### 21.3 Recommended cadence

Phases 0–1 → review R1 → Phases 2–4 (M1) → review R2 → Phase 5 → R3 → Phase 6 → R4 → Phase 7 → R5 → Phase 8–9 → R6 → Phase 10 (validation runs; freeze; `--final`) → M2 → R7 → Phase 11 → Phase 12. After each phase the agent produces a short walkthrough artefact (what passed, measured numbers, deviations).


---

## 22. Final research contribution and limitations

### 22.1 Contribution (as it may be claimed after the experiments, subject to their outcomes)

Q-RAPID formulates QaaS resource management as a **hierarchical hybrid optimisation problem** whose three layers — orchestration (PPO), allocation optimisation (QUBO/Ising + VQE with a CP-SAT fallback) and circuit adaptation (DDQN + classical parameter optimisation) — exchange execution and solver feedback. The plan contributes (i) a controlled, reproducible local testbed for studying cross-layer adaptation; (ii) an explicit information-availability discipline (no oracle, no exact statevector, no surrogate output reaching agents); (iii) an uncertainty-aware, non-double-counting SLA/cost/profit model with signed provider economics; (iv) a validated, audited surrogate methodology for training under expensive quantum-solver calls; (v) a budget-matched, pre-registered evaluation protocol with paired traces, config-level splits, effect sizes, multiple-comparison control and mandatory reporting of unfavourable comparisons; and (vi) three optional modules (E1–E3) that test noise-informed warm starts, graph-attention encoders and Pareto/AASF/Nash selection. Whether the *combination* helps is unknown until measured; it is not presented as unprecedented (§2.3).

### 22.2 Limitations

Synthetic backends and noise; ≤ 14-qubit windows (myopic allocation of ≤ 4 jobs); classical simulation of quantum circuits (no hardware-speed inference); simplified optimiser noise (Level 1, validated only for `n ≤ 8`); possible limited statistical power in the `standard` profile; PPO for S5–S7 may need surrogate-assisted training (Mode H) if real-solver training is too slow, with the associated sim-to-real risk; E3's iterated linearisation has no convergence guarantee; E1's warm start uses a classical relaxation and must be judged against that relaxation; the independence assumption in `p_viol`; and the absence of real-QPU evidence.

### 22.3 Traceability: contribution → experiment → metric → code → output

| Contribution / question | Experiment | Primary metrics (field) | Produced by | Output |
|---|---|---|---|---|
| C1 hierarchical framework (RQ1, RQ4) | Track B: S1–S7, ablations | `joint_reward`, `sla_real_rate`, `profit`, `client_cost_net_mean`, `utilisation` (`EpisodeMetrics`) | `track_b_orchestration.py` | P07–P10, `statistics.csv` (F-orch) |
| C2 adaptive ansatz (RQ2) | Track A; S3 vs S4, S5 vs S6 | feasible-found rate, `norm_gap`, `p_alloc_feas`, `n_2q`, `depth` (`SolverMetrics`) | `track_a_solver_benchmark.py` | P02–P05 (F-solver) |
| C3 quantum-route competitiveness and overhead (RQ3) | Track A matched budgets; S2 vs S5/S6; overhead study | `norm_gap`, `n_evals`, `modelled_latency_s`, `laptop_wall_s` breakdown, fallback rate | same + `studies/overhead` | P03, P04, P06, P16 |
| C4 noise/connectivity adaptivity (RQ5) | §16.6 | entangler density, `n_2q`, init distribution, `norm_gap` per cell | `study_noise_adaptivity.py` | P13 |
| C5 uncertainty-aware objective | chance-threshold and weight sensitivity; calibration | Brier score, reliability curve, rank stability (Kendall τ) | `study_penalty_weight_sensitivity.py` | P11, P12, P15 |
| C6 surrogate methodology (RQ9) | §16.7 | coverage, ECE, shift-flag rate, sim-to-real gap | `study_surrogate_validity.py` | P14 |
| C7 E1 (RQ6) | §11.1 arms | evaluations-to-feasible, `p_alloc_feas`, `p_qubo_consistent`, `norm_gap` | `ext_e1.py` | P18 |
| C8 E2 (RQ7) | §11.2 + OOD | joint reward on `ood_*`, parameter count, `norm_gap` OOD | `ext_e2.py` | P17, P19 |
| C9 E3 (RQ8) | §11.3 | hypervolume, Nash product, signed profit, Jain index, violation rate, solver multiplier | `ext_e3.py` (`E3Metrics`) | P20 |
| C10 protocol (all) | splits, traces, pre-registration | leakage tests, hashes | `eval/*`, `aggregate_and_plot.py` | `manifest.json`, `wins_losses.csv` |

### 22.4 Final validation record (performed on this document before release)

**Method.** (a) Scratch numerical checks of the plan's mathematics (throw-away scripts, not delivered, no project code); (b) automated scans of this document for cross-references, constants and type names; (c) manual review against the eleven checks of the revision brief. Results:

| # | Check | Result |
|---|---|---|
| 1 | **Equations consistent** | Ising mapping (§5.7/§9.2): `h, J, offset` formulas reproduce QUBO energies on all basis states of 200 random QUBOs (n = 2–10), max abs error 8·10⁻¹⁵, plus the hand-derived golden vector (`h = (−1, 0), J₀₁ = 0.5, offset = 1`; energies `0.5, −0.5, 1.5, 2.5`). Golden tests G-A and G-B (§9.3) were rebuilt independently and reproduce the stated numbers exactly (G-A: `0, 0.3, 0.9, 1.8, 2.1, 8.4`; G-B: `0.6 / 0.3 / 0.3 / 0.6`). G-D slack property verified exhaustively. Lemma (§5.6): 300 random tiny pairwise-capacity instances per setting — `κ ∈ {1.5, 2, 4, 8}`: 300/300 global minimisers feasible and equal to the brute-force feasible optimum; negative control `κ = 0.5` (lemma precondition violated): only 158/300. The lemma was **not** tested in slack mode (stated as not covered). Statevector memory `M(n) = 16·2ⁿ` recomputed (n = 14 → 262,144 B). DDQN state blocks sum to 48 (16+10+5+10+7); PPO observation blocks to 64 (40+8+6+6+4); action table at `n = 14, |E| = 91` has 228 ≤ 256 entries. |
| 2 | **Contracts agree across modules** | Automated scan: 137 `§` cross-references, all resolve (the single hit, `§6.11`, is a deliberate pointer to V1). The type-name scan found auxiliary types used but undefined (config, errors, simulator helpers, observation sub-types, `SystemSpec`, `E3Metrics`, `AdaptivityRow`); they were added in §14.14 and the scan now lists only literal aliases, `BaseModel` and the V1 name inside the change note. Constants (`OBS_DIM_PPO = 64`, `STATE_DIM_DDQN = 48`, `A_MAX = 256`, `QUBIT_CAP_HARD = 14`, `QUBIT_CAP_TRAIN = 12`) each have exactly one value throughout. A V1 inconsistency (window planning ignored slack qubits) was found and fixed (§14.3). |
| 3 | **Resource limits consistent** | Caps 14 / 12 / 9 are used identically in §12.6, §14.3, §16.2 and Gate 3. Planning peak-memory model (§5.9): `n = 14, g = 24` → 1.3 MiB (NumPy) / 7.6 MiB (PennyLane backprop) ≪ 512 MB ceiling; `n = 24` NumPy → 1.5 GiB (allowed only with `--allow-large`, ceiling 4096 MB); `n = 26` NumPy → 6.1 GiB and PennyLane backprop → 31 GiB are rejected by the guard. |
| 4 | **No training uses unavailable deployment information** | Matrix §6.1 is enforced by `ObservableState`, invariance tests (Gates 6–7) and `verify_no_leakage.py`. **Three deliberate, documented exceptions:** (i) the privileged reward `R_priv` — an ablation, flagged, excluded from online use and main tables; (ii) oracle-based labels for the surrogate and environment-side construction of surrogate outcomes — never visible to a policy; (iii) the optimiser's *ideal-mode* analytic energy objective (a simplification relative to shot-based hardware), covered by a shot-mode sensitivity study. Agent states and the deployable DDQN reward use shot estimates and the deployable greedy baseline. |
| 5 | **Surrogate cannot leak oracle performance into reported quantum results** | Surrogate rows are tagged `solver_mode = "surrogate"`, written to a separate file, rejected by the aggregator (negative test, Gate 10), and every checkpoint must pass a real-solver validation before use. **Residual risk, stated honestly:** a policy can exploit surrogate error; mitigations are pessimistic sampling, shift detection, recalibration and the sim-to-real gap report. |
| 6 | **Each contribution has an experiment** | §22.3 (C1–C10 ↔ RQ1–RQ9 ↔ experiments ↔ metrics ↔ code ↔ plots). |
| 7 | **Every claimed metric is measurable** | Each metric named in §22.3 and §16 exists as a field of `EpisodeMetrics`, `SolverMetrics`, `E3Metrics`, `AdaptivityRow` or the surrogate audit report (automated field scan: none missing). |
| 8 | **Realistic on a 16 GB M2** | Memory is trivial at the caps (§5.9). Time is the real constraint: §12.8 marks every timing as *(measure)*; the largest risk is real-VQE PPO training, handled by the Mode R/H decision rule (§15.3) and by shrinking profile sizes rather than lifting caps. |
| 9 | **Baseline completable before extensions** | M1 (classical system) at Phase 4, M2 (full baseline prototype, evaluated) at Phase 10; E1–E3 only in Phase 11; an import-graph test and "all gates pass with extensions disabled" enforce independence. |
| 10 | **Change log** | Separate file `Q_RAPID_IMPLEMENTATION_PLAN_V2_CHANGELOG.md`. |

**Items flagged as scientifically questionable or impractical (explained, not papered over):**

1. *Real-VQE PPO training may be too slow.* Whether Mode R fits in 3 h is unknown until measured; Mode H carries a sim-to-real risk that the audit can detect but not eliminate.
2. *E1 and entanglers.* `CNOT/CZ` destroy a warm start at `θ = 0`; the plan adds `CRY` (E1 only) rather than claiming warm-starting works with the baseline gate set. The theoretical shot-count claim from the earlier research sketch (`S ∝ λ⁻²`) is **not** carried into the plan as a result; it holds only under a global-depolarising assumption and is left as a hypothesis to examine empirically.
3. *E3 and Nash bargaining on a discrete set.* No convergence or axiomatic guarantee; convexification by time-sharing is a hypothesis, not a design element.
4. *Level-1 noise.* Cannot establish hardware-relevant ansatz rankings; validated against Level 2 only for `n ≤ 8`.
5. *Statistical power.* The `standard` profile yields 48 test traces per system; per-family inference is descriptive.
6. *`p_viol` independence.* Approximation; calibration is measured, not assumed.
7. *Dependency pins.* The brief requires verification in the target environment; that is impossible from this session, so pins are candidates and Phase 0 is the gate (§12.1, §12.4).
8. *Brief's file name.* The brief refers to `Q_RAPID_IMPLEMENTATION_PLAN.md`; the delivered V1 is `IMPLEMENTATION_PLAN.md` and was truncated at §6.11. V2 treats that file as the baseline and completes the missing parts.


### 22.5 Change log

See the separate file `Q_RAPID_IMPLEMENTATION_PLAN_V2_CHANGELOG.md` (V1 → V2).

---

## Appendix A — ADR template (`docs/adr/ADR-0000-template.md`)

```markdown
# ADR-XXXX: <title>
- Status: proposed | accepted | superseded by ADR-YYYY
- Date / Phase / Author (agent run id):
- Context: what problem or discrepancy triggered this decision (plan section, test failure, measurement)
- Options considered (with cost, risk, effect on contracts and on scientific claims):
- Decision:
- Consequences (contracts changed, tests added/changed, results affected, threats-to-validity update):
- Verification: how the decision was tested
```

## Appendix B — Deviation log entry (`docs/DEVIATIONS.md`)

`ID · date · phase · plan section · deviation · reason · impact on results/claims · linked ADR · approved by (human)`.

## Appendix C — Model/run manifest fields

`agent, system, run_id, git_hash, plan_version, config_hash, trace_set_hash, seed, train_seed, solver_mode, observation_mode, privileged_reward, library versions, steps/episodes, validation metrics, selected, freeze_hash, created_utc`.
