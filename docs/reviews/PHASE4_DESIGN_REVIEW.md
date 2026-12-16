# Phase 4 Design Review — Classical Solvers, Fallback, Statistics, and M1

- **Project:** Q-RAPID / RAQO
- **Phase:** 4 (Classical solvers, classical fallback branches, S1, statistics, Pareto/hypervolume, Track-B classical runner -> Milestone M1)
- **Review Identifier Note:** `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` (§19.1, §19.2, §13) reserves `R2` for Phase 5 (`docs/reviews/R2_quantum_vqe.md`). Following the repository's `PHASE{N}_*.md` naming established by `PHASE2_HUMAN_SIGNOFF.md`, `PHASE3_INDEPENDENT_REVIEW.md`, and `PHASE3_HUMAN_SIGNOFF.md`, this pre-Phase-4 review is filed as `docs/reviews/PHASE4_DESIGN_REVIEW.md` so `R2` remains reserved for Phase 5.
- **Authoritative Spec:** `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` (§§5.3–5.5, §7.5–7.7, §10.1–10.4, §14.1–14.4, §14.11–14.14, §16.1–16.3, §17.2–17.3, §19–20)
- **Baseline Verified:**
  - Branch `main` at `18c630b86a308c09df9ad09d932d71045d7ea36d` (`docs: record human Gate 3 approval for b5c96ad`)
  - Approved Phase 3 implementation: `b5c96ad48d7dc38a52d08febc3ac31dc45c5beff` (per `docs/reviews/PHASE3_HUMAN_SIGNOFF.md`)
  - Preserved immutable tags: `gate-0-green` (`8b56732`), `gate-1-green` (`c72d0b1`), `gate-2-green` (`6d57a1d`), `gate-2-approved` (`87e9e29`), `gate-3-green` (`00c72b6`)
- **Date:** 2026-12-16
- **Reviewer:** Project owner (approved D-1 through D-9 with safeguards)
- **Decision:** PROCEED (Phase 4 classical scope only; Phases 5–12 remain gated)

---

## 1. Scope and Phase Boundaries

Phase 4 delivers **Milestone M1 (complete classical baseline system)** covering:

1. **`src/qrapid/solvers/`** (§10.2–10.3, §14.11):
   - `cpsat.py`: `SolveResult`, `solve_cpsat`
   - `heuristics.py`: `greedy`, `local_search`, `random_sampling`, `brute_force`
   - `fallback.py`: `FallbackReason`, classical-route and classical-safety branches of `solve_round`
2. **`src/qrapid/metrics/`** (§14.12, §17.3):
   - `stats.py`: `bootstrap_ci`, `paired_wilcoxon`, `cliffs_delta_paired`, `hodges_lehmann_shift`, `cohens_dz`, `holm_bonferroni`, `jain_fairness`, `brier`, `reliability_curve`
   - `pareto.py`: `pareto_front`, `hypervolume`
   - `collectors.py`: `EpisodeMetrics`, `SolverMetrics`, `compute_joint_reward_tick`, `summarize_episode` (classical Track-B emission + provenance metadata)
   - `plots.py` & `tables.py` (minimal M1 classical CSV/JSON/summary/plot emitters only, preserving Phase 10 multi-system/quantum plot scaffolding cleanly)
3. **Track-B classical runner & System S1** (§10.1, §10.4, §14.11, §20 Gate 4 / M1):
   - Extend `src/qrapid/baselines/schedulers.py` to support `greedy_window`, `cpsat_window`, and `cpsat_full_queue` alongside `fcfs`, `round_robin`, `best_fit`, `min_min`
   - System `S1` classical orchestration runner (`HeuristicOrchestrator` with `prov=1`, `balanced`, `edf`, `budget_level=1`, `route="classical"` + CP-SAT on window via `solve_round`)
   - M1 `smoke` runner support (`experiments/track_b_orchestration.py`, `experiments/run_all_benchmarks.py --classical-only` / M1 smoke path, or explicit decision on `make smoke` behavior — see §10 D-2)

**Strict exclusions (untouched at 0 bytes until Phases 5–12):**
- `src/qrapid/quantum/{ansatz,decoder,engines,qaoa,resources,sampling,vqe}.py` (Phase 5)
- `src/qrapid/agents/{__init__,circuit_controller,ddqn,features,ppo_train,rewards}.py` and `src/qrapid/envs/{circuit_env,instance_factory,qaas_env}.py` (Phases 5–7)
- `src/qrapid/surrogate/*` (Phase 7), `src/qrapid/raqo/*` (Phase 8), `src/qrapid/api/*` (Phase 9), `src/qrapid/extensions/*` (Phase 11)
- No test/OOD split reads without `--final`; no surrogate-mode rows; no `privileged_reward=1`.

---

## 2. Repository Inspection and Phase 2/3 Dependencies

Direct inspection of current production code confirms exact interfaces and invariants Phase 4 depends on:

| Phase 2/3 Symbol | Actual Location | Contract / Behaviour Verified in Code | Phase 4 Dependency |
|---|---|---|---|
| `AllocationInstance`, `Allocation`, `RoundSolution`, `SolverTelemetry`, `DEFER`, `SystemSpec`, `Job`, `BackendState` | `src/qrapid/core/types.py` | Frozen/mutable dataclasses matching §14.2 & §14.14. `DEFER = -1`. `RoundSolution` includes `solver_used: Literal["vqe","cpsat","greedy","defer_all"]`, `laptop_wall_s: dict[str, float]`, `telemetry: SolverTelemetry`. | All `solvers/*`, `metrics/collectors.py`, S1 runner |
| `Config`, `ObjectiveWeights`, `PenaltyConfig`, `BudgetLevel`, `load_config`, `save_config_snapshot`, `config_hash` | `src/qrapid/core/config.py` | Validated Pydantic models; includes Phase 2 CC-001 fields `refund_fraction: float = 0.5` and `energy_price: float = 0.10`. `reward.profit_scale` defaults to `1.0` in `configs/default.yaml`. | `solve_round`, `S1`, `compute_joint_reward_tick`, `cpsat_time_limit_s` |
| `QUBIT_CAP_HARD = 14`, `MAX_ELIGIBLE_PER_JOB = 3`, `JOBS_Q_MAX = 16`, `MEM_CEILING_MB = 512`, `assert_memory_ok` | `src/qrapid/core/constants.py` | Binding caps and analytical statevector memory checks. | `brute_force`, `solve_round` (`QUBIT_CAP`), `cpsat_full_queue` (`JOBS_Q_MAX`) |
| `QubitBudgetExceeded`, `InfeasibleInstance`, `ContractError` | `src/qrapid/core/errors.py` | Strict error hierarchy; never silently coerce invalid shapes/dtypes. | All validators, solvers, stats |
| `derive_seed`, `make_rng`, `spawn_rngs` | `src/qrapid/core/seeding.py` | SHA-256 deterministic seed derivation & `np.random.default_rng`. | Single-seed CP-SAT, `local_search`, `random_sampling`, `bootstrap_ci`, Track-B runner |
| `check_allocation`, `validate_global_budget`, `validate_int_array`, `qubit_count`, `_resolve_local_index_map` | `src/qrapid/allocation/feasibility.py` | Exact hard-constraint validator (`allow_defer`, per-backend integer capacity, `total_client_cost <= g_budget + 1e-12`); rejects bool/complex/float-truncation/NaN/overflow via `ContractError`. | Every classical solver validates output via `check_allocation`; `solve_round` calls `qubit_count` |
| `build_instance`, `QueuePolicy` (`"fcfs" \| "edf" \| "priority_edf"`) | `src/qrapid/allocation/model.py` | Builds qubit-capped windows (`max_window=4` default), handles `e_ref` via `resolve_e_ref`, records `skipped_for_cap` and `pruned_options` in `meta`. | `S1`, `cpsat_window`, `greedy_window`, and `cpsat_full_queue` (with `qubit_cap=sys.maxsize`, `max_window=JOBS_Q_MAX`) |
| `compute_defer_cost`, `raw_cost_matrix`, `resolve_e_ref` | `src/qrapid/allocation/costs.py` | `defer_cost >= 1.0`; signed profit; rejects missing/non-positive/non-finite/bool/complex `E_ref` without hardcoding `58.5049`. | `greedy_window`, `cpsat_window`, `cpsat_full_queue` |
| `QuboProblem` (`objective_vector`, `decode`, `feasible_mask`, `n`), `QuboBuilder`, `bits_matrix` | `src/qrapid/quantum/qubo.py` | Strictly binary pre-cast validation in `decode`, exact MSB-first `bits_matrix(n)`, `objective_vector()` sets `+inf` on infeasible states and exact unshifted `cost_offset + b @ cost_vec` on feasible states. | `heuristics.brute_force(qp)`, `solve_round` `benchmark_oracle` |
| `QaaSSimulator`, `TickSummary`, `calibrate_arrival_rate`, `calibrate_profit_scale` | `src/qrapid/envs/qaas_sim.py` | Exposes `observable_state()`, `queue()`, `backend_states()`, `apply_provisioning()`, `execute()`, `advance()`, `update_telemetry()`, `completed_records`, `expired_jobs`. | S1 and Track-B baselines |
| `HeuristicOrchestrator`, `FixedProvisioner`, `run_scheduler_baseline` | `src/qrapid/baselines/policies.py`, `schedulers.py` | `HeuristicOrchestrator` defaults `(prov=1, preset="balanced", policy="edf", budget_level=1, route="classical")`; `schedulers.py` raises `NotImplementedError` for `greedy_window`, `cpsat_window`, `cpsat_full_queue` and returns a `dict` (see Conflict D-1). | Phase 4 baseline completion & S1 |
| `generate_split_configs`, `draw_trace_seeds`, `verify_split_disjointness` | `src/qrapid/eval/splits.py` | Refuses `test`, `ood_workload`, `ood_topology` without `final_unlocked=True`. | Track-B classical evaluation & M1 smoke |

---

## 3. Mathematical Formulation and Design Details

### 3.1 CP-SAT Exact Formulation (`solvers/cpsat.py`)

Given an `AllocationInstance` with $N = |\text{jobs}|$, local candidate backend indices $j \in \{0, \dots, M_{\text{local}}-1\}$ mapped from global `inst.backend_idx`, demand vector $q \in \mathbb{Z}_{\ge 1}^N$, capacity vector $Q \in \mathbb{Z}_{\ge 0}^{M_{\text{local}}}$, optional `global_budget` $B_{\text{glob}} \in [0, \infty)$, and `allow_defer` $\in \{\text{False}, \text{True}\}$:

1. **Decision variables:**
   - For each job $i \in \{0, \dots, N-1\}$ and eligible option $o \in \{0, \dots, |E_i|-1\}$: Boolean $x_{i,o} \in \{0, 1\}$.
   - If `inst.allow_defer == True`: Boolean $x_{i,\text{DEFER}} \in \{0, 1\}$.
2. **One-hot assignment constraint per job $i$:**
   $$\sum_{o \in E_i} x_{i,o} + \mathbb{I}[\text{allow\_defer}]\, x_{i,\text{DEFER}} = 1 \quad (\text{via } \texttt{model.AddExactlyOne})$$
   - If `inst.allow_defer == False` and $|E_i| == 0$ for any job $i$, the model is structurally infeasible; immediately return `SolveResult(allocation=None, objective=None, status="INFEASIBLE", ...)`.
3. **Backend capacity constraints per local backend $j$:**
   $$\sum_{i=0}^{N-1} \sum_{\substack{o \in E_i \\ \text{loc}(o.\text{backend\_idx}) = j}} q_i\, x_{i,o} \le Q_j$$
4. **Optional global budget constraint (`inst.global_budget is not None`):**
   - Per V2 §10.2: client cost scaled to integer milli-units ($\times 10^3$):
     $$\sum_{i=0}^{N-1} \sum_{o \in E_i} \operatorname{round}(10^3 \cdot \text{client\_cost}_{i,o})\, x_{i,o} \le \left\lfloor 10^3 \cdot B_{\text{glob}} + 10^{-6} \right\rfloor$$
   - **Precision risk (see Decision D-5):** Because $\operatorname{round}(10^3 c)$ introduces up to $\pm 5\times 10^{-4}$ quantization error per term, an assignment feasible in milli-units could violate `check_allocation`'s exact float guard (`total_client_cost <= g_budget + 1e-12`), or miss a tight feasible point. Post-solve verification MUST call `check_allocation(inst, assign)` so `SolveResult.allocation.feasible` never disagrees with `check_allocation`. Decision D-5 asks the human reviewer whether to keep V2 §10.2's `×1000` (with post-solve guard) or promote `×10^6` (matching objective precision) via ADR.
5. **Linear objective (scaled to integer micro-units $\times 10^6$):**
   $$\min \sum_{i=0}^{N-1} \left( \sum_{o \in E_i} \operatorname{round}(10^6 \cdot \text{raw\_cost}[i][o])\, x_{i,o} + \mathbb{I}[\text{allow\_defer}]\, \operatorname{round}(10^6 \cdot \text{defer\_cost}[i])\, x_{i,\text{DEFER}} \right)$$
   - **Post-solve recomputation (§10.2):** Never compute `objective` from the integer objective divided by $10^6$. Instead, read Boolean values `solver.Value(x)` for the selected options and sum the unscaled `float64` `raw_cost[i][o]` / `defer_cost[i]`.
   - **Integer overflow safety:** Validate every finite cost/budget bound so scaled sums fit strictly within CP-SAT safe int64 range (`<= 1e15`); out-of-range numeric magnitudes raise `ContractError` rather than silent OR-Tools `MODEL_INVALID` or int64 wraparound.
6. **Solver parameters & status mapping:**
   - `solver.parameters.max_time_in_seconds = float(time_limit_s)`
   - `solver.parameters.num_search_workers = int(num_workers)` (default `1` for determinism)
   - `solver.parameters.random_seed = int(seed)`
   - Status mapping (§10.2):
     - `cp_model.OPTIMAL` → `"OPTIMAL"`
     - `cp_model.FEASIBLE` → `"FEASIBLE"`
     - `cp_model.INFEASIBLE` → `"INFEASIBLE"`
     - `cp_model.UNKNOWN` → `"TIMEOUT"`
     - `cp_model.MODEL_INVALID` or raised exception (including `ImportError` when OR-Tools unavailable) → `"ERROR"`
   - `solver` metadata string: `f"ortools_cpsat:{ortools_version}"` (or `"ortools_cpsat:unavailable"` if import fails).

### 3.2 Heuristic Solvers & Exact Brute Force (`solvers/heuristics.py`)

Exact V2 §10.2 signatures preserved:
- `greedy(inst: AllocationInstance, order: Literal["fcfs", "edf", "priority"] = "fcfs") -> Allocation`
  - Orders job indices `0..N-1` deterministically by:
    - `"fcfs"`: `(job.arrival_tick, job.job_id, idx)`
    - `"edf"`: `(job.deadline_tick, job.arrival_tick, job.job_id, idx)`
    - `"priority"`: `(-job.priority, job.deadline_tick, job.arrival_tick, job.job_id, idx)`
    - Unknown `order` raises `ContractError` (also confirm `"priority_edf"` mapping policy in D-6).
  - Maintains `rem_cap = inst.capacity.copy()` and `rem_budget = inst.global_budget` (float or `None`).
  - For each job `i` in order, considers options `o` satisfying `rem_cap[loc(o.backend_idx)] >= demand[i]` and (`rem_budget is None or o.client_cost <= rem_budget + 1e-12`).
  - If at least one capacity-and-budget-feasible option exists, selects `argmin_o (raw_cost[i][o], o)` — wait: if `allow_defer` is `True` and `min raw_cost > defer_cost[i]`, wait: check V2 §10.2 docstring carefully:
    `"For each job in order choose the min raw_cost option with remaining capacity, else DEFER (if allowed)."`
    Wait: what if `defer_cost[i] < raw_cost[i][o]`? Even if `defer_cost` is usually `>= 1.0` and `raw_cost` usually `< 1.0`, if an option has `raw_cost > defer_cost` and `allow_defer` is True, should greedy prefer `DEFER` if cheaper or strictly follow `"choose min raw_cost option with remaining capacity, else DEFER"`? Checking `opt_cost <= defer_cost` vs strict option-first greedy is noted in Open Decisions (strict V2 option-first only differs on unusually high-cost options; enforcing `rem_budget` prevents Gate 4 failure when `global_budget` is active!).
  - Always validates final `assign` with `check_allocation(inst, assign)` and computes exact `float64` `objective`. Guaranteed `feasible == True` whenever `allow_defer == True` (assuming `global_budget >= 0` or `None`, because `DEFER` uses 0 capacity and 0 budget).
  - If `allow_defer == False` and some job has no feasible option left, assigns the lowest-`raw_cost` option (or `DEFER` if 0 options, resulting in `feasible=False` via `check_allocation`).

- `local_search(inst: AllocationInstance, start: Allocation | None, rng: np.random.Generator, max_iters: int = 200) -> Allocation`
  - Validate `max_iters >= 0` and inputs; require explicit `rng: np.random.Generator`.
  - Starting solution: if `start is None`, initialize via `greedy(inst)`; if `start` is supplied, validate length and recompute `(ok, obj)` via `check_allocation`. If `start` is infeasible and `allow_defer` is True, keep feasible fallback (`greedy(inst)`) only if `start` itself was invalid; otherwise if `start.feasible == True`, never accept any infeasible move or higher-objective move (`obj_new < obj_curr - 1e-12`).
  - Neighborhood at each iteration (best-improvement hill climb):
    1. **Single-job re-assignments:** `(i, o_new)` for all `i`, `o_new ∈ E_i ∪ ({DEFER} if allow_defer)`.
    2. **Pair swaps / two-job exchanges:** pairs `((i1, o1_new), (i2, o2_new))` with `i1 < i2` where `i1` moves to `o1_new` and `i2` moves to `o2_new` — specifically swapping backends / freeing a slot for the second job (`(E_{i1} ∪ {DEFER}) × (E_{i2} ∪ {DEFER})`, excluding single-job moves). For `N_w <= 4`, `<= 4` choices/job gives at most `6 × 9 = 54` pairs per iteration (microseconds); for `N <= 16`, restrict 2-job exchanges to `(i1, i2)` pairs that share at least one backend (or where `i1` currently occupies a backend `i2` can use), keeping worst-case iteration cost small and deterministic (`< 1 ms` per round).
  - Determinism: scan moves in deterministic order; optional deterministic random tie-breaking among equal-best improvements using `rng`, stopping cleanly when no improving feasible move exists or `max_iters` is reached.
  - Guarantee: if `start.feasible`, output satisfies `out.feasible == True` and `out.objective <= start.objective + 1e-12`.

- `random_sampling(inst: AllocationInstance, n_samples: int, rng: np.random.Generator) -> Allocation`
  - Validate `n_samples >= 0`; require explicit `rng`.
  - If `n_samples == 0`: return `DEFER`-all if `inst.allow_defer` else return infeasible fallback (`assign=[0 if len(opts)>0 else DEFER ...]`, `feasible=False`).
  - For each draw, sample per job `i` uniformly over `list(range(len(inst.options[i]))) + ([DEFER] if inst.allow_defer else [])` using `rng.integers(...)` (avoiding variable-order leakage). Evaluate feasibility via `check_allocation` and track lowest-objective feasible sample. If none feasible, return `DEFER`-all (`allow_defer=True`) or the lowest-violation / last sample marked `feasible=False` (`allow_defer=False`).

- `brute_force(qp: QuboProblem) -> tuple[Allocation, float]`
  - Enforce `qp.n <= QUBIT_CAP_HARD` (`14`): raise `QubitBudgetExceeded(qp.n, QUBIT_CAP_HARD)` if `qp.n > QUBIT_CAP_HARD`.
  - Call `obj_vec = qp.objective_vector()` (shape `(2**n,)`, `float64`, `+inf` where `feasible_mask()` is False).
  - If `np.all(np.isinf(obj_vec))`: raise `InfeasibleInstance("QuboProblem has no feasible allocation")`.
  - `best_idx = int(np.argmin(obj_vec))`; decode `bits = bits_matrix(qp.n)[best_idx]` via `qp.decode(bits)`; verify `alloc.feasible` and return `(alloc, float(obj_vec[best_idx]))`.

### 3.3 Classical Fallback Policy (`solvers/fallback.py`)

Exact V2 §10.3 `FallbackReason` (9-member `str, Enum`) and `solve_round` signature (plus optional keyword `prev_telemetry: SolverTelemetry | None = None` and `qubit_cap_hard: int | None = None`? Note `cfg.qubit_cap_hard` is already on `cfg: Config`! Adding `prev_telemetry: SolverTelemetry | None = None` with default obeys §14.1 signature rule):

```text
solve_round(inst, route, budget_level, cfg, controller, rng, *,
            quality_guard_tau=None, benchmark_oracle=False,
            mode="real", surrogate=None, prev_telemetry=None) -> RoundSolution
```

Phase 4 executes all classical branches and safety boundaries:
1. Validate inputs: `route ∈ {"classical", "quantum_first"}`, `mode ∈ {"real", "surrogate"}`, `budget_level ∈ cfg.budgets`, valid `AllocationInstance`.
2. **Branch 1 — `route == "classical"`:**
   - Compute `greedy_sol = greedy(inst)` (tiny ~10 µs overhead, supplies `greedy_objective` for telemetry and immediate safety fallback).
   - Call `res = solve_cpsat(inst, time_limit_s=cfg.cpsat_time_limit_s, num_workers=1, seed=seed_derived)`.
   - Record `laptop_wall_s["cpsat"] = res.wall_time_s`, `n_qubits = 0`, `n_circuit_evals = 0`, `n_1q = 0`, `n_2q = 0`, `depth = 0`, `p_alloc_feas = None`, `p_qubo_consistent = None`, `quantum_candidate_feasible = None`, `quantum_candidate_objective = None`.
   - If `res.status in ("OPTIMAL", "FEASIBLE")` and `res.allocation is not None` and `res.allocation.feasible`:
     `solver_used = "cpsat"`, `fallback_reason = FallbackReason.PPO_CLASSICAL_ONLY.value`.
   - Else (`"INFEASIBLE"`, `"TIMEOUT"`, `"ERROR"`):
     - If `greedy_sol.feasible`: `solver_used = "greedy"`, `fallback_reason = FallbackReason.CPSAT_FAILED_GREEDY.value`.
     - Else if `inst.allow_defer`: build `DEFER`-all `Allocation` (`assign=[DEFER]*N`, verified via `check_allocation`), `solver_used = "defer_all"`, `fallback_reason = FallbackReason.CPSAT_FAILED_GREEDY.value`.
     - Else: raise `InfeasibleInstance("CP-SAT, greedy, and defer_all all failed (allow_defer=False)")`.
   - `modelled_latency_s = res.wall_time_s` (measured CP-SAT CPU/wall time per §7.6 & §10.3 step 10).
3. **Branch 2 — `route == "quantum_first"` with `qubit_count(inst) > cfg.qubit_cap_hard` or `QubitBudgetExceeded`:**
   - Detect `n > cfg.qubit_cap_hard` (or `QuboBuilder.build` raises `QubitBudgetExceeded`) → execute the same CP-SAT → greedy → defer_all classical fallback chain, recording `fallback_reason = FallbackReason.QUBIT_CAP.value` (unless CP-SAT itself fails and falls back to greedy/defer_all, in which case record `CPSAT_FAILED_GREEDY` and preserve `laptop_wall_s["cpsat"]`).
4. **Branch 3 — Unimplemented Phase 5/7 live paths (`route == "quantum_first"` with `n <= cap_hard`, or `mode == "surrogate"`):**
   - Because Phase 5 (`vqe.py`, `engines.py`, `sampling.py`, `decoder.py`) and Phase 7 (`surrogate/*`) are strictly out of scope in Phase 4 (`0` bytes), attempting live VQE or surrogate execution in Phase 4 MUST raise `NotImplementedError("Quantum VQE / surrogate execution requires Phase 5/7")`, NOT silently masquerade as `VQE_EXCEPTION`! Phase 5/8 will wire those steps directly into the clean hook in `solve_round`.
5. **Oracle benchmark hook (`benchmark_oracle=True`):**
   - If `benchmark_oracle=True`: compute `oracle_objective` cleanly without leaking it to any agent or decision! For `n_qubits <= cfg.qubit_cap_hard` (or using `brute_force` on `QuboProblem` when available / `solve_cpsat` exact verification), record `oracle_objective` strictly for evaluation metrics. (When `inst` has `qubit_count > QUBIT_CAP_HARD` e.g. `cpsat_full_queue`, `oracle_objective` is either `None` or from exact full-queue CP-SAT without invoking `brute_force` above `n=14`.)
6. **Telemetry EMA update (`SolverTelemetry`):**
   - With `alpha = 0.1`, update `fallback_rate_ema`, `p_alloc_feas_ema` (kept at `prev.p_alloc_feas_ema` or `1.0` on classical route since quantum didn't run), `opt_latency_ema_ticks` (`modelled_latency_s / 60.0`), `gap_vs_greedy_ema` (`0.0` or clipped `(greedy_obj - sol_obj) / max(1e-9, N * c_scale)`), `last_route`, `last_budget`.

### 3.4 Statistics and Pareto/Hypervolume (`metrics/stats.py`, `metrics/pareto.py`)

All §14.12 signatures, input validation (reject empty/NaN/Inf/shape mismatch with `ContractError`), and deterministic algorithms:

- `bootstrap_ci(x, stat=np.mean, n_boot=10_000, alpha=0.05, seed=0) -> tuple[float, float, float]`
  - Require 1D finite array of length `n >= 1`, `n_boot >= 1`, `0 < alpha < 1`.
  - Compute `point = float(stat(arr))`; sample `(n_boot, n)` indices via `make_rng(seed)` in bounded memory chunks (e.g. chunk size `1000` so RAM stays `< 4 MiB` even for large `n`); take `np.quantile(boot_stats, [alpha / 2.0, 1.0 - alpha / 2.0])`; return `(point, lo, hi)`.
- `paired_wilcoxon(a, b) -> tuple[float, float]`
  - Require matching 1D finite arrays `len(a) == len(b) >= 1`.
  - Compute `d = a - b`. If `np.all(d == 0.0)`, return `(0.0, 1.0)` (avoids `scipy.stats.wilcoxon` ValueError on all-zero differences). Otherwise invoke `scipy.stats.wilcoxon(a, b, zero_method="wilcoxon", alternative="two-sided")` and return `(float(res.statistic), float(res.pvalue))`.
- `cliffs_delta_paired(a, b) -> float`
  - Require matching 1D finite arrays `len(a) == len(b) >= 1`.
  - Paired sign dominance (Cliff 1993 matched-pairs delta): `float(np.mean(np.sign(a - b)))` ∈ `[-1.0, 1.0]`. *(Pending confirmation in D-7 vs all-pairs Cliff's δ.)*
- `hodges_lehmann_shift(a, b) -> float`
  - Require matching 1D finite arrays `len(a) == len(b) >= 1`.
  - Exact paired Hodges–Lehmann estimator: median of Walsh averages `(d[i] + d[j]) / 2.0` for all `0 <= i <= j < n`, where `d = a - b`.
- `cohens_dz(a, b) -> float`
  - Require matching 1D finite arrays `len(a) == len(b) >= 1` (`n >= 2` for `ddof=1`; if `n == 1`, return `0.0` or raise `ContractError` — specify `ContractError` for `n < 2`).
  - If `std(d, ddof=1) == 0.0`: return `0.0` if `mean(d) == 0.0` else `math.copysign(math.inf, mean(d))` (or guard; recommend finite/ContractError vs `0.0` — handle zero variance deterministically).
- `holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, tuple[float, bool]]`
  - Validate `0.0 <= p <= 1.0` finite and `0.0 < alpha < 1.0`. Handle empty `{}` -> `{}`.
  - Sort items by `(pval, name)` for `r = 0..m-1`; compute step-down adjusted p-value `adj_r = min(1.0, max(prev_adj, (m - r) * p_r))`. Sequential rejection: reject up to first `r` with `(m - r) * p_r > alpha` (equivalently `adj_r <= alpha`).
- `jain_fairness(x) -> float`
  - Require non-empty 1D finite non-negative array (`x >= 0.0`). If `sum(x^2) == 0.0`, return `1.0` (all equal at 0). Otherwise `float((np.sum(x) ** 2) / (len(x) * np.sum(x ** 2)))`.
- `brier(p, y) -> float`
  - Require matching 1D finite arrays (`p in [0, 1]`, `y in {0, 1}` exact); return `float(np.mean((p - y) ** 2))`.
- `reliability_curve(p, y, bins: int = 10) -> dict[str, Any]`
  - Validates inputs and `bins >= 1`; computes equal-width `[0, 1]` bin statistics (`bin_edges`, `prob_pred`, `prob_true`, `counts`, `ece`) matching §15.2/§16.8/Gate 7 requirements.
- `pareto_front(F: np.ndarray) -> np.ndarray` and `hypervolume(F: np.ndarray, ref: np.ndarray) -> float` (`metrics/pareto.py`)
  - **Direction convention (V2 §11.3 line 756):** **All objectives minimised.** Point $u$ dominates $v$ iff $\forall k: u_k \le v_k$ and $\exists k: u_k < v_k$. Returns unique non-dominated rows (preserving deterministic lexicographical order).
  - **Exact `hypervolume(F, ref)` for $1 \le d \le 5$:** Validate `F.ndim == 2`, `ref.shape == (d,)`, `1 <= d <= 5` (raise `ContractError` for `d == 0` or `d > 5` per §14.12 limit). Filter points strictly inside reference box (`np.all(F < ref, axis=1)`); if none survive, return `0.0`. Compute exact dominated Lebesgue measure via non-dominated reduction + recursive dimension-sweep / inclusion-exclusion / HSO (Height-Split / WFG-style slicing in `float64`), cross-checked in Gate 4 against brute-force coordinate-grid union of hyperrectangles on random point sets for $d \in \{2, 3, 4, 5\}$.

### 3.5 `EpisodeMetrics`, Joint Reward, System `S1`, and Scheduling Baselines

- **`EpisodeMetrics` (`metrics/collectors.py`, §14.12):**
  Contains all 35 metric fields listed in §14.12 plus optional provenance fields (`system`, `split`, `config_id`, `seed`, `train_seed`, `solver_mode`, `observation_mode`, `privileged_reward`, `git_hash`, `config_hash`).
- **`compute_joint_reward_tick(summary: TickSummary, reward_cfg: RewardConfig, s_p: float, e_scale: float, t_ref: float) -> float` (§5.5):**
  - Client component (`r^C_t`):
    - Mean over `n_comp = max(1, summary.n_completed)` for `(client_cost_net_sum, latency_norm_sum, quality_loss_sum)` when `summary.n_completed > 0`, else `0.0`;
    - Violation fraction `V_t = (n_viol_late + n_viol_fid + n_viol_budget + n_viol_expired) / n_resolved` when `n_resolved = n_completed + n_viol_expired > 0`, else `0.0`. *(Note: expired jobs contribute 0 revenue/cost/latency/quality-loss and +1 violation in `TickSummary`, matching §5.4 and `qaas_sim.py` lines 422–449.)*
    - `r_c = -(w_c * c_net_mean + w_l * lat_mean + w_s * v_t + w_q * q_mean)` (or `0.0` if `n_resolved == 0`).
  - Provider component (`r^P_t`):
    - `P̃_t = np.clip(summary.profit / (s_p * reward_cfg.profit_scale), -reward_cfg.profit_clip, reward_cfg.profit_clip)` *(see Decision D-3 on `s_p` vs `reward_cfg.profit_scale`!)*
    - `Û_t = min(1.0, summary.busy_slot_ticks / summary.prov_slot_ticks)` if `summary.prov_slot_ticks > 0` else `0.0`
    - `Ê_t = summary.energy_sum / e_scale`
    - `T̂_opt,t = min(1.0, summary.opt_latency_ticks / t_ref)`
    - `r_p = w_p * P̃_t + w_u * Û_t - w_e * Ê_t - w_o * T̂_opt,t`
  - Joint: `float(np.clip(lam * r_p + (1.0 - lam) * r_c, -reward_cfg.clip, reward_cfg.clip))`.
- **Windowed/Queue Baselines & `S1`:**
  - `greedy_window`: each tick, build windowed `AllocationInstance` (`qubit_cap = cfg.qubit_cap_hard`, `policy = "fcfs"`, `balanced` preset), solve with `heuristics.greedy(inst, order="fcfs")`, dispatch non-DEFER assignments.
  - `cpsat_window`: each tick, build the same windowed `AllocationInstance`, solve with `solve_cpsat(inst, time_limit_s=cfg.cpsat_time_limit_s, num_workers=1, seed=tick_seed)` (falling back to `greedy` -> `defer_all` if needed), dispatch non-DEFER assignments.
  - `cpsat_full_queue`: each tick, build un-capped queue instance (`qubit_cap = sys.maxsize`, `max_window = JOBS_Q_MAX` (`16`), `max_eligible = len(catalog)` or `MAX_ELIGIBLE_PER_JOB` — see §10 D-9), solve with `solve_cpsat(inst, time_limit_s=min(2.0, max(cfg.cpsat_time_limit_s, 2.0)), num_workers=1, seed=tick_seed)`.
  - **`S1`:** `HeuristicOrchestrator` (`SystemSpec(name="S1", orchestrator="heuristic", route_forced="classical", budget_level_fixed=1, feedback=True)` -> `prov=1`, `"balanced"`, `"edf"`, `budget=1`, `"classical"`) calls `FixedProvisioner(1)`, `build_instance(...)`, `solve_round(inst, route="classical", ...)`, `sim.execute(...)`, `sim.advance()`, and logs `RoundSolution` + `TickSummary` -> `EpisodeMetrics`.

---

## 4. Edge Cases, Failure Handling, and Numerical Validation

1. **Empty / degenerate `AllocationInstance`:**
   - `len(jobs) == 0` -> raise `ContractError` cleanly across `solve_cpsat`, `greedy`, `local_search`, `random_sampling`, `QuboBuilder` (while `build_instance` handles empty queues by returning `(None, remaining_queue)`).
   - A job with `0` options and `allow_defer == True` -> CP-SAT/greedy deterministically pick `DEFER`.
   - A job with `0` options and `allow_defer == False` -> CP-SAT returns `"INFEASIBLE"`, greedy returns `feasible=False`, `solve_round` raises `InfeasibleInstance` (since `defer_all` cannot be feasible).
2. **Malformed inputs (`ContractError`, never silent coercion):**
   - `bool`, `complex`, `NaN`, `±inf`, or int64-overflowing `raw_cost`, `defer_cost`, `global_budget`, `client_cost`, `time_limit_s <= 0`, `max_iters < 0`, `n_samples < 0`.
   - Mismatched lengths (`options`, `raw_cost`, `defer_cost`, `demand`, `capacity`, `backend_idx`), non-integer or `< 0` capacities, non-integer or `< 1` demands, invalid `order`/`route`/`mode`.
   - Stats/Pareto: empty arrays, mismatched paired lengths, `NaN`/`Inf`, negative entries in `jain_fairness`, probabilities outside `[0, 1]` or non-binary targets in `brier`/`reliability_curve`, `d == 0` or `d > 5` in `hypervolume`, `n < 2` in `cohens_dz`.
3. **Solver failure & timeout handling:**
   - Forced CP-SAT timeout (`time_limit_s = 1e-4` on a non-trivial instance, e.g. `12-16` jobs / tight knapsack `global_budget`) returning `"TIMEOUT"`, plus mocked `INFEASIBLE` / `ERROR` / missing-OR-Tools `"ERROR"` -> `solve_round` deterministically enters `greedy`, or `defer_all` if `greedy` fails, logging exact `FallbackReason.CPSAT_FAILED_GREEDY`.
   - Every solver returns `SolveResult` / `Allocation` checked by `check_allocation(inst, assign)` so an infeasible solution can never be labelled `feasible=True`.
4. **Full-queue vs window dominance mathematical subtlety (D-9):**
   - If job subsets differ (`inst_win` skipped jobs for `qubit_cap`), raw `sum_{i in inst_win} cost_i` can be smaller than `sum_{i in inst_full} cost_i` when per-job `raw_cost > 0`. The true queue-level comparison adds `defer_cost` for any queued job omitted from `inst_win`:
     $$\text{QueueObj}(Q, W, \text{assign}_W) = \text{alloc}_W.\text{objective} + \sum_{i \in Q \setminus W} \text{defer\_cost}[i]$$
     Then with `Q_len <= JOBS_Q_MAX` (`16`) and identical eligibility pruning rules, `cpsat_full_queue`'s optimum is **mathematically guaranteed** $\le \text{QueueObj}(\text{cpsat\_window})$ on every queue! Gate 4 will test both same-job comparisons and queue-objective comparisons.

---

## 5. Reproducibility, Determinism, and Provenance

- **No global RNG:** Static scan checks all Phase 4 modules for `np.random.seed`, `np.random.rand`, `random.seed`, etc. Every stochastic routine accepts explicit `rng` or `seed`.
- **Single-threaded CP-SAT:** All benchmark and test invocations of `solve_cpsat` default to `num_workers = 1` and pass an explicit deterministic integer `seed` derived from `derive_seed(...)`.
- **Paired trace replay:** `S1` and all scheduling baselines (`fcfs`, `round_robin`, `best_fit`, `min_min`, `greedy_window`, `cpsat_window`, `cpsat_full_queue`) replay identical `ScenarioTrace` objects verified by SHA-256 `content_hash`.
- **Version & snapshot recording:** Record exact OR-Tools (`9.15.6755`), SciPy (`1.18.1`), NumPy (`2.5.5`), Pandas (`3.1.2`), Matplotlib (`3.11.2`) versions via `core.manifest.create_manifest`, `config_snapshot.yaml`, `git_hash`, `config_hash`, and trace hashes in M1 smoke output folders (`results/<run_id>/`).
- **Locked splits untouched:** `test`, `ood_workload`, and `ood_topology` splits remain inaccessible unless `--final` is explicitly supplied (`PermissionError` enforced by `eval/splits.py`).

---

## 6. Runtime & Memory Feasibility (MacBook Air M2, 16 GB RAM, CPU-only)

| Workload / Component | Problem Size | Expected Runtime | Peak Working Memory | Status vs `512 MiB` Cap |
|---|---|---|---|---|
| `solve_cpsat` (window) | `<= 4` jobs, `<= 16` vars | `< 1 ms` per call (1 worker) | `< 5 MiB` solver arena | Safe |
| `solve_cpsat` (full queue) | `<= 16` jobs, `<= 64` vars | `1–5 ms` typical (`2.0 s` hard limit) | `< 10 MiB` | Safe |
| `heuristics.{greedy,local_search}` | `N <= 16` | `< 0.5 ms` per call | `< 1 MiB` | Safe |
| `heuristics.brute_force` | `n <= 14` (`2^14 = 16,384`) | `< 2 ms` per call | `< 2 MiB` (`M(14) = 256 KiB`) | Safe |
| `bootstrap_ci` (`n_boot=10_000`) | `n <= 500` | `10–40 ms` | `< 4 MiB` (chunked `1,000` rows) | Safe |
| `hypervolume` (`d <= 5`) | `|F| <= 64`, `d <= 5` | `< 5 ms` | `< 1 MiB` | Safe |
| Gate 4 500-instance CP-SAT vs brute-force sweep | `500` instances (`n <= 12..14`) | `~1–3 s` | `~300 MiB` process RSS | Safe |
| M1 Track-B `smoke` (8 classical systems × `18` train+val traces × `120` ticks) | `~17,280` ticks total (`~6,480` CP-SAT solves) | `~15–25 s` | `~310–350 MiB` process RSS | Safe |

---

## 7. Scientific Validity & Threat Assessment

- **What Phase 4 proves:** Exact baseline optimality of windowed CP-SAT vs brute force (`n <= 14`), deterministic behavior of classical fallback safety nets under timeouts/failures/infeasibility, unbiased implementation of statistical tests and multi-objective hypervolume, and quantification of the **windowing penalty** (`cpsat_full_queue` vs `cpsat_window`) purely under synthetic simulator dynamics.
- **What Phase 4 CANNOT claim:** Any comparison with VQE/QAOA/DDQN/PPO (not yet implemented), any statistical significance from `smoke` profile traces (`1–2` configs/family — descriptive sanity check only), or hardware runtime superiority.
- **Zero oracle leakage:** Keep `S1` and online `solve_round` strictly consuming `ObservableState` / `AllocationInstance` without ever passing `brute_force` or oracle solutions into online decisions. `benchmark_oracle=True` is strictly off inside decision policies and restricted to metric/benchmark passes.

---

## 8. Gate 4 Acceptance Criteria, Verification Strategy & Commands

Following `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` §20 Gate 4 & M1:

1. **Solvers:**
   - CP-SAT optimum == `brute_force` optimum within `1e-9` across **500 randomized feasible instances** (`n <= 14`, both pairwise and slack capacity encodings, with and without active `global_budget`).
   - Exact OR-Tools status mapping (`OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `TIMEOUT`, `ERROR` incl. unavailable dependency mock).
   - Forced timeout (`time_limit_s = 1e-4` on a non-trivial knapsack/multi-job instance and injected timeout) falls through to `greedy` with `CPSAT_FAILED_GREEDY`.
   - `greedy` returns `feasible == True` whenever `allow_defer == True` (including under active `global_budget`).
   - `local_search` never returns a worse objective than a feasible `start` across 200 randomized starts/seeds.
   - `defer_all` path triggers cleanly when CP-SAT and greedy fail (`allow_defer=True`); `allow_defer=False` infeasible escalation raises `InfeasibleInstance`.
   - `fallback` classical branches (`PPO_CLASSICAL_ONLY`, `QUBIT_CAP`, `CPSAT_FAILED_GREEDY`) and `benchmark_oracle` pass without leaking oracle data.
2. **Baselines, S1 & M1:**
   - `cpsat_full_queue` queue objective `<= cpsat_window` queue objective on identical queues across diverse scenarios.
   - `S1` and all 7 scheduling baselines (`fcfs`, `round_robin`, `best_fit`, `min_min`, `greedy_window`, `cpsat_window`, `cpsat_full_queue`) complete `smoke` traces deterministically and emit all `EpisodeMetrics` columns cleanly without any quantum code imported.
   - Cross-cutting checks: import graph confirms zero imports from `qrapid.extensions`, `quantum.{vqe,qaoa,engines}`, `agents.ddqn`, or `surrogate`; no global RNG; `QUBIT_CAP_HARD` respected; test/OOD splits remain locked.
3. **Statistics & Pareto (`metrics/stats.py`, `pareto.py`):**
   - `bootstrap_ci` 95% CI covers true mean in `>= 93%` (`>= 465/500`) of 500 simulated normal/skewed experiments (with fixed seed).
   - `paired_wilcoxon` matches `scipy.stats.wilcoxon` exactly on diverse paired vectors and handles all-zero difference vectors without crashing.
   - `holm_bonferroni` matches a hand-verified step-down example.
   - `hypervolume` (`d ∈ {2, 3, 4, 5}`) matches an independent brute-force grid/rectangle-union reference across randomized Pareto sets, and `pareto_front` filters dominated points strictly under minimization.
   - `jain_fairness`, `brier`, `reliability_curve`, `cliffs_delta_paired`, `hodges_lehmann_shift`, and `cohens_dz` match analytical/hand-computed values and reject malformed inputs.

**Planned Gate 4 Verification Commands:**
- `make gate-0 && make gate-1 && make gate-2 && make gate-3 && make gate-4`
- `.venv/bin/python -m pytest -q -m "review"`
- `make test`
- M1 classical smoke command (exact invocation per D-2 resolution, e.g. `.venv/bin/python experiments/run_all_benchmarks.py --profile smoke --classical-only`) verifying `raw/track_b_episodes.csv.gz`, `summary/summary.json`, `manifest.json`, `config_snapshot.yaml`, and M1 plots under `results/<run_id>/`.

---

## 9. Exact Phase 4 File Plan (After Sign-Off)

Files to implement/update upon approval (keeping Phase 5–12 stubs at `0` bytes):
1. `src/qrapid/solvers/__init__.py`
2. `src/qrapid/solvers/cpsat.py`
3. `src/qrapid/solvers/heuristics.py`
4. `src/qrapid/solvers/fallback.py`
5. `src/qrapid/metrics/__init__.py`
6. `src/qrapid/metrics/stats.py`
7. `src/qrapid/metrics/pareto.py`
8. `src/qrapid/metrics/collectors.py`
9. `src/qrapid/metrics/tables.py` & `src/qrapid/metrics/plots.py` (minimal M1 classical exporters/plots only)
10. `src/qrapid/baselines/schedulers.py` (add `greedy_window`, `cpsat_window`, `cpsat_full_queue`, `run_s1_episode` / `EpisodeMetrics` resolution per D-1)
11. `experiments/track_b_orchestration.py`, `experiments/aggregate_and_plot.py`, `experiments/run_all_benchmarks.py` (classical-only M1 path per D-2)
12. `tests/test_phase4_classical_solvers.py` & `tests/integration/test_s1_end_to_end.py`
13. `docs/CONTRACT_CHANGES.md`, `docs/DEVIATIONS.md`, `docs/adr/ADR-0003-...` (for any approved deviation/contract clarification), `docs/THREATS_TO_VALIDITY.md`, `docs/FINDINGS.md`

---

## 10. Approved Human Decisions & Safeguards (D-1 through D-9)

Recorded from explicit project-owner approval (2026-12-16) and documented in `docs/adr/ADR-0003-phase4-solvers-metrics-contracts.md`, `docs/CONTRACT_CHANGES.md`, and `docs/DEVIATIONS.md`:

1. **D-1 — `run_scheduler_baseline` & `run_scheduler_trace` (APPROVED):**
   - Implement `run_scheduler_trace(...) -> dict[str, Any]` for raw tick-level summaries and update `run_scheduler_baseline(...) -> EpisodeMetrics` per V2 §14.11.
   - Update only the two Gate 2 call sites in `tests/test_phase2_simulator.py` to inspect `EpisodeMetrics` / `run_scheduler_trace(...)` while preserving every Gate 2 invariant without weakening assertions (`ADR-0003`, `CC-002`).

2. **D-2 — Minimum Classical-Only M1 `smoke` Path (APPROVED):**
   - Implement the minimum classical-only M1 `smoke` path across `experiments/track_b_orchestration.py`, `experiments/aggregate_and_plot.py`, `experiments/run_all_benchmarks.py`, `metrics/collectors.py`, `metrics/tables.py`, and `metrics/plots.py` so `make smoke` runs all classical systems (`S1` + 7 scheduling baselines) and emits CSV/JSON/plots without importing or implementing any Phase 5+ quantum/RL/surrogate code.

3. **D-3 — Calibrated Normalization Scales in `joint_reward` (APPROVED):**
   - Load `profit_scale_S_P`, `E_scale`, and `T_ref` from `calibration.json`, supporting validated explicit overrides and applying `reward.profit_scale` (`profit / (S_P * reward.profit_scale)`).
   - Reject missing, `bool`, `complex`, non-finite, zero, or negative calibration values (`ContractError`).
   - Preserve exact denominators in `r^C_t`: `n_completed` (`max(1, n_completed)` when `> 0`, else `0.0`) for `client_cost_net`, `latency_norm`, and `quality_loss`; `n_resolved = n_completed + n_viol_expired` for `V_t`.

4. **D-4 — `EpisodeMetrics` Schema & Provenance Fields (APPROVED):**
   - Define `EpisodeMetrics` and `SolverMetrics` in `src/qrapid/metrics/collectors.py` containing all 35 §14.12 metric fields plus the 10 provenance fields (`system`, `split`, `config_id`, `seed`, `train_seed`, `solver_mode`, `observation_mode`, `privileged_reward`, `git_hash`, `config_hash`), with optional provenance/quantum-only fields explicitly nullable where appropriate (`CC-002`).

5. **D-5 — Conservative `×1e6` CP-SAT `global_budget` Integer Scaling (APPROVED WITH SAFEGUARD):**
   - Scale `global_budget` constraint in `solve_cpsat` by `1_000_000` (`1e6`) instead of V2 §10.2 `1_000` (`ADR-0003`, `DEV-003`) with explicit numeric-range & int64-overflow validation before model construction.
   - Use conservative integer rounding: term weight `ceil(client_cost * 1e6 - 1e-12)` (`>= client_cost * 1e6 - 1e-12`) and RHS `floor(global_budget * 1e6 + 1e-12)` so the CP-SAT integer constraint **never relaxes** the unscaled float budget (`sum(client_cost) <= global_budget + 1e-12`).
   - Always validate returned solution feasibility with `check_allocation(inst, assign)` on the original unscaled instance.

6. **D-6 — `greedy(inst, order=...)` Ordering & `DEFER` Comparison (APPROVED):**
   - Retain V2 §10.2 signature `order: Literal["fcfs", "edf", "priority"] = "fcfs"` (`"priority_edf"` mapped by orchestrator/callers or documented alias).
   - Compare cheapest capacity-and-budget-feasible backend option cost `best_opt_cost` against `defer_cost[i]` (when `allow_defer=True`): choose `DEFER` strictly when `defer_cost[i] < best_opt_cost`.
   - Deterministic tie-breaking: on exact tie `best_opt_cost == defer_cost[i]`, prefer executing the option (`argmin (raw_cost, option_idx)`); among equal `raw_cost` options, choose lowest `option_idx`. Explicit Gate 4 tests cover `defer_cost < best_opt_cost`, `defer_cost == best_opt_cost`, and `defer_cost > best_opt_cost`.

7. **D-7 — `cliffs_delta_paired` & All-Zero `paired_wilcoxon` (APPROVED):**
   - Define `cliffs_delta_paired(a, b) = float(np.mean(np.sign(a - b)))` (matched within-pair dominance in `[-1.0, 1.0]`).
   - Return `(0.0, 1.0)` from `paired_wilcoxon(a, b)` when all paired differences `a - b == 0` (preventing `scipy.stats.wilcoxon` failure on identical vectors). Document and test edge cases.

8. **D-8 — Unavailable OR-Tools Handling in `solve_cpsat` (APPROVED):**
   - Catch `ImportError` on `ortools.sat.python.cp_model` inside `solve_cpsat` and return `SolveResult(allocation=None, objective=None, status="ERROR", wall_time_s=..., solver="ortools_cpsat:unavailable:<msg>")` so `solve_round` activates the greedy -> defer_all fallback (`CPSAT_FAILED_GREEDY`). Never silently disguise unexpected internal exceptions as dependency unavailability (`solver="ortools_cpsat:exception:<Type>"`).

9. **D-9 — `cpsat_full_queue` vs `cpsat_window` Dominance Proof & Property Test (APPROVED WITH PROPERTY-TEST REQUIREMENT):**
   - Use consistent eligibility pruning (`max_eligible = MAX_ELIGIBLE_PER_JOB = 3`) and identical objective/chance weights across `cpsat_window` (`qubit_cap = cfg.qubit_cap_hard`, `max_window = 4`) and `cpsat_full_queue` (`qubit_cap = sys.maxsize`, `max_window = JOBS_Q_MAX = 16`).
   - **Dominance proof & exact validity conditions:** For any queue $Q$ of length $|Q| \le 16$ where `allow_defer = True` and `raw_cost` of non-selected jobs is positive/bounded, define total queue objective $\text{QueueObj}(Q, W, a) = \text{alloc}.\text{objective}(W, a) + \sum_{i \in Q \setminus W} \text{defer\_cost}[i]$ (implicitly deferring jobs outside window $W$). Every feasible windowed solution $a_W$ extends to a feasible full-queue solution $\tilde{a}_Q$ matching $a_W$ on $W$ and assigning `DEFER` to $Q \setminus W$ with identical queue objective (using identical capacities, `global_budget`, and `DEFER` zero resource cost). Since `cpsat_full_queue` minimizes over all feasible assignments on $Q$ (including $\tilde{a}_Q$), $\text{obj}(\text{cpsat\_full\_queue}(Q)) \le \text{QueueObj}(\text{cpsat\_window}(Q))$ holds identically (provided `solve_cpsat` achieves `OPTIMAL`, `allow_defer=True`, `|Q| <= 16`, and conservative budget scaling matches). Conversely, raw `alloc.objective` without adding skipped `defer_cost` need NOT satisfy `<=` when `W != Q` and selected costs are positive — this distinction is documented and property-tested across generated queues in Gate 4.

---

## 11. Exact Gate 4 Acceptance Test Matrix & Sign-Off

Every Gate 4 criterion (`@pytest.mark.gate4` in `tests/test_phase4_classical_solvers.py` and `tests/integration/test_s1_end_to_end.py`) maps to an explicit test:

1. `test_cpsat_matches_brute_force_500_instances` — 500 random instances (`n <= 14`, pairwise + slack + `global_budget` cases), verifying exact agreement within `1e-9` and `check_allocation` equivalence.
2. `test_cpsat_status_mapping_timeout_error_unavailable_and_budget_rounding` — verifies `OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `TIMEOUT` (`time_limit_s = 1e-4`), `ImportError -> ERROR` (D-8), generic exception -> `ERROR`, int overflow guard, and D-5 conservative `×1e6` budget boundary behavior.
3. `test_heuristics_greedy_local_search_random_and_brute_force` — verifies `greedy` feasibility whenever `allow_defer=True` (with/without active `global_budget`), D-6 `defer_cost < best_opt_cost` / `==` tie-breaking / `>` option preference across `fcfs`/`edf`/`priority`, `local_search` monotone non-worsening over 200 seeds + pair-swap escape, `random_sampling` determinism/DEFER fallback, and `brute_force` exactness + `QUBIT_CAP_HARD` rejection.
4. `test_fallback_classical_branches_timeout_defer_all_and_infeasible` — verifies `PPO_CLASSICAL_ONLY`, `QUBIT_CAP`, forced `time_limit_s=1e-4 -> CPSAT_FAILED_GREEDY` (`greedy`), `greedy` failure -> `defer_all`, `allow_defer=False -> InfeasibleInstance`, `benchmark_oracle`, `SolverTelemetry` EMA updates, and `NotImplementedError` on unimplemented Phase 5/7 live quantum/surrogate execution.
5. `test_cpsat_full_queue_vs_window_dominance_property` — randomized queue property tests (`|Q| <= 16`, D-9) proving `QueueObj(cpsat_full_queue) <= QueueObj(cpsat_window) + 1e-9` and explicitly checking same-job window equality vs skipped-job counterexample on raw unpadded window sum.
6. `test_stats_bootstrap_wilcoxon_holm_jain_brier_and_pareto_hypervolume` — 500-experiment 95% bootstrap CI empirical coverage (`>= 93%`, >= 465/500), `paired_wilcoxon` parity with `scipy` + all-zero difference `(0.0, 1.0)`, `cliffs_delta_paired`, `hodges_lehmann_shift`, `cohens_dz`, hand-verified `holm_bonferroni`, `jain_fairness`, `brier` + `reliability_curve`, `pareto_front` (minimization), and exact `hypervolume` vs brute-force grid/union across random sets (`d in {2,3,4,5}`).
7. `test_s1_baselines_episode_metrics_reward_calibration_and_m1_smoke` — validates D-3 calibrated reward scale loading & rejection of invalid scales, S1 end-to-end deterministic trace execution (`tests/integration/test_s1_end_to_end.py`), all 7 baselines (`fcfs`, `round_robin`, `best_fit`, `min_min`, `greedy_window`, `cpsat_window`, `cpsat_full_queue`) emitting full 35+10 `EpisodeMetrics` columns, import-graph isolation (zero quantum/RL/surrogate/extension imports), and classical-only `make smoke` producing CSV/JSON/plots cleanly.

- **Decision:** **`PROCEED`** (approved by Project owner on 2026-12-16 subject to D-1 through D-9 safeguards)
- **Reviewer:** Project owner
- **Date:** 2026-12-16
