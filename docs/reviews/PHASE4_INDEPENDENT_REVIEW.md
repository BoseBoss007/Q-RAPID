# Phase 4 Independent Technical Audit

- **Project:** Q-RAPID / RAQO
- **Audit Scope:** Complete working-tree Phase 4 implementation vs last human-approved baseline commit `18c630b86a308c09df9ad09d932d71045d7ea36d` (`docs: record human Gate 3 approval for b5c96ad`)
- **Audit Mode:** Strictly read-only verification and independent adversarial probing (no production files, tests, configs, dependencies, commits, or tags modified)
- **Date:** 2026-12-16
- **Final Recommendation:** `PROCEED` (zero blocking or high-severity defects; two non-blocking `MEDIUM` hardening items `F-1` and `F-2` documented for human disposition before tagging `gate-4-green` or proceeding to Phase 5 `R2`)

---

## 1. Scope and Exact Commit / Worktree Identity

- **HEAD:** `18c630b86a308c09df9ad09d932d71045d7ea36d` on branch `main`
- **Diff against `18c630b`:** `20 files changed, 2346 insertions(+), 27 deletions(-)` plus `5` new untracked implementation/test/doc files:
  - Modified docs: `docs/CONTRACT_CHANGES.md`, `docs/DEVIATIONS.md`, `docs/FINDINGS.md`, `docs/THREATS_TO_VALIDITY.md`
  - Modified production/experiment modules: `src/qrapid/solvers/{__init__,cpsat,fallback,heuristics}.py`, `src/qrapid/metrics/{__init__,collectors,pareto,plots,stats,tables}.py`, `src/qrapid/baselines/{__init__,schedulers}.py`, `experiments/{aggregate_and_plot,run_all_benchmarks,track_b_orchestration}.py`
  - Modified existing tests: `tests/test_phase2_simulator.py` (`+15/-5` net lines in diff, preserving all Gate 2 invariants per `D-1`)
  - New untracked files: `docs/adr/ADR-0003-phase4-solvers-metrics-contracts.md`, `docs/reviews/PHASE4_DESIGN_REVIEW.md`, `src/qrapid/solvers/_common.py`, `tests/test_phase4_classical_solvers.py`, `tests/integration/test_s1_end_to_end.py`
  - Plus this uncommitted audit document: `docs/reviews/PHASE4_INDEPENDENT_REVIEW.md`
- **Generated runtime artefacts:** `.gitignore`d outputs under `results/m1_smoke_seed0/` (`raw/track_b_episodes.csv.gz`, `summary/summary.json`, `tables/classical_m1_summary.{csv,tex}`, `plots/P07_m1_classical_reward_sla.{png,pdf}`, `plots/P08_m1_classical_tradeoff.{png,pdf}`, `config_snapshot.yaml`, `env_info.json`, `manifest.json`). No accidental tracked artefacts or dependency changes (`pyproject.toml`, `requirements.*` untouched).

---

## 2. Independent Test Results

All gates, design-review tests, full pytest suite, and `make smoke` were executed independently against the audited working tree on macOS arm64 (`.venv/bin/python` 3.12.14):

| Command | Independent Observed Outcome | Wall Time |
|---|---|---|
| `make gate-0` | `7 passed, 56 deselected` | `18.46 s` |
| `make gate-1` | `6 passed, 57 deselected` | `15.32 s` |
| `make gate-2` | `20 passed, 43 deselected` | `19.58 s` |
| `make gate-3` | `15 passed, 48 deselected` | `17.18 s` |
| `make gate-4` | `9 passed, 54 deselected` | `40.41 s` |
| `.venv/bin/python -m pytest -q -m "review"` | `6 passed, 57 deselected` | `15.58 s` |
| `make test` | `63 passed` | `48.48 s` |
| `make smoke` | Exit `0` -> `results/m1_smoke_seed0` | Included in `3m33s` run |

Inspection of `git diff 18c630b -- tests/test_phase2_simulator.py` confirms only the two D-1 call sites (`test_simulator_determinism` lines 131–143 and `test_baseline_schedulers_capacity_and_accounting` lines 314–330) were updated to test both `run_scheduler_trace` and `run_scheduler_baseline -> EpisodeMetrics` with zero weakened or removed assertions.

---

## 3. Mathematical Verification & Adversarial Probing

Independent probes executed cleanly against the live modules confirmed:

1. **CP-SAT Formulation & Scaling (`src/qrapid/solvers/cpsat.py`):**
   - Boolean $x_{i,o}$ (`x_{i,DEFER}` when `allow_defer`), `AddExactlyOne` per job, integer capacity $\sum q_i x_{i,o} \le Q_j$, objective $\operatorname{round}(10^6 \cdot \text{raw\_cost})$, deterministic 32-bit `random_seed = int(seed) & 0x7FFFFFFF`, post-solve unscaled `float64` recomputation, and `check_allocation` verification (`lines 98–215`).
   - Overflow safety (`_common.py:19,70-82`) rejects `1e16`, `1e308`, `10**400`, complex numbers, booleans, `NaN`, zero demand, and empty job lists with `ContractError`.
   - Missing OR-Tools `ImportError` maps explicitly to `SolveResult(status="ERROR", solver="ortools_cpsat:unavailable:...")` (`lines 76–85`), distinct from solver exceptions (`solver="ortools_cpsat:error:..."`).
   - Conservative `×1e6` `global_budget` rounding (`ceil(c * 1e6 - 1e-12)` vs `floor(B * 1e6 + 1e-12)`) guarantees the float budget is never relaxed (`500/500` match against `brute_force` within `1e-9` in Gate 4), while conservatively rejecting tight non-representable sums such as `1/3 + 1/3 + 1/3 <= 1.0` (verified independently: CP-SAT defers one job at `obj=1.7` vs unscaled `greedy` `[0,0,0]` at `obj=0.3`). See Note `F-7`.
2. **Heuristics (`src/qrapid/solvers/heuristics.py`):**
   - `greedy` enforces both capacity and remaining `global_budget` (`lines 65–69`), compares `defer_cost[i] < best_opt_cost` (`lines 75–77`), deterministically breaks exact ties in favour of execution (`[0]`), supports `"fcfs"`, `"edf"`, `"priority"`, and always returns `feasible=True` when `allow_defer=True`.
   - `local_search` evaluates both 1-job moves and 2-job simultaneous exchanges (`lines 155–182`), guarantees monotone non-worsening from any feasible `start`, repairs an infeasible `start` (`[0, 0]` on `cap=[1]` -> `[0, -1]`, `obj=1.6`), and rejects invalid choice indices (`[99] -> ContractError`).
   - `brute_force` delegates to `QuboProblem.objective_vector()` and enforces `QUBIT_CAP_HARD = 14` (`QubitBudgetExceeded`).
3. **Fallback Routing (`src/qrapid/solvers/fallback.py`):**
   - Verified `PPO_CLASSICAL_ONLY`, `QUBIT_CAP`, `CPSAT_FAILED_GREEDY` (`TIMEOUT`/`ERROR` -> `greedy` -> `defer_all`), `InfeasibleInstance` when `allow_defer=False`, `benchmark_oracle` separation, and explicit `NotImplementedError` on unimplemented Phase 5 (`quantum_first` within qubit cap) and Phase 7 (`mode="surrogate"`) branches (`lines 145–170`).
4. **Statistics & Pareto (`src/qrapid/metrics/{stats,pareto}.py`):**
   - `bootstrap_ci` (`n=1` -> `(5.0, 5.0, 5.0)`; chunked 1,000-row resampling; `>= 93%` empirical 95% CI coverage over 500 draws), `paired_wilcoxon` (`scipy` parity + `(0.0, 1.0)` on all-zero diffs, `(0.0, 0.25)` on constant `[1,1,1]` shift), `cliffs_delta_paired` (`mean(sign(a-b))`), `hodges_lehmann_shift`, `holm_bonferroni` (empty `{}` -> `{}` + hand-verified 5-hypothesis monotonic step-down), `jain_fairness`, `brier` (rejects `bool` dtype targets), and `reliability_curve`.
   - `pareto_front` (minimization dominance + deduplication) and `hypervolume` (`1 <= d <= 5`; exact match `<= 1e-9` across `d in {2..5}` against brute-force coordinate-grid union; correctly handles duplicates, negative coordinates `[-2,-1]/[-1,-3]` -> `4.0` wrt `[0,0]`, `d=1` -> `0.8`, boundary `p_k == ref_k`, and rejects `d=0` or `d=6` with `ContractError`).
5. **Metrics, Reward & Schemas (`src/qrapid/metrics/collectors.py`):**
   - Verified `EpisodeMetrics` has exact 45 fields (35 §14.12 fields + 10 §14.1 provenance fields).
   - Verified `compute_joint_reward_tick` separates `n_completed` (`client_cost_net`, `latency_norm`, `quality_loss`) from `n_resolved = n_completed + n_viol_expired` (`V_t`), applies `S_P * reward.profit_scale`, `E_scale`, `T_ref` from `calibration.json` with validated overrides, and rejects missing/non-finite/zero/negative/bool scales with `ContractError`.
   - Verified `verify_rows_hygiene` refuses `solver_mode="surrogate"`, `privileged_reward=1`, and `observation_mode="exact_sim"`.
6. **Window vs Full-Queue Dominance (`cpsat_full_queue` vs `cpsat_window`):**
   - Queue-level dominance `obj_full <= obj_win + sum_{outside_eligible} defer_cost` holds mathematically and empirically over 60 randomized queues (`|Q| <= 16`) under matched `MAX_ELIGIBLE_PER_JOB = 3` pruning and `allow_defer=True`.

---

## 4. Audit Findings

### F-1 [MEDIUM] — `run_scheduler_trace` omits `round_solutions`, masking CP-SAT fallbacks & solver breakdown in `cpsat_window` / `cpsat_full_queue`
- **File & Lines:** `src/qrapid/baselines/schedulers.py:220`, `253–269`, `287`, `326`
- **Reproducible Example:** Call `run_scheduler_baseline("cpsat_window", trace, cfg, make_rng(0))` when CP-SAT times out (`cfg.cpsat_time_limit_s` exceeded -> falls back to `greedy` at line 267). Inspect `em.fallback_rate`, `em.fallback_by_reason`, `em.gap_vs_greedy_mean`, and `em.laptop_wall_breakdown`.
- **Technical Explanation:** `round_solutions: list[RoundSolution] = []` (`line 220`) is never appended to inside the loop (`lines 253–269`). Consequently `summarize_episode` receives `round_solutions=[]`, emitting `fallback_rate == 0.0`, `fallback_by_reason == {}`, `gap_vs_greedy_mean == None`, and `laptop_wall_breakdown == {"total": ...}` even if line 267 fell back from CP-SAT to `greedy`. *(Note: `run_classical_s1_episode` populates `round_solutions` properly.)*
- **Contract Impact:** Does not violate Gate 4 unit tests, but degrades telemetry fidelity for `cpsat_window` / `cpsat_full_queue` in Track-B `EpisodeMetrics`.
- **Required Correction:** Populate `RoundSolution` records (or solver status/fallback/wall breakdown) when executing `cpsat_window`, `cpsat_full_queue`, and `greedy_window` inside `run_scheduler_trace`.

### F-2 [MEDIUM] — `summary.json` embeds non-deterministic `laptop_wall_total_s`, preventing bit-identical `summary.json` hashes across repeated runs
- **File & Lines:** `src/qrapid/metrics/tables.py:52–62`
- **Reproducible Example:** Run `run_classical_smoke(profile="smoke", seed=11, ...)` twice into two temporary directories (`d1`, `d2`). Observed: `(d1 / "summary" / "summary.json").read_text() != (d2 / "summary" / "summary.json").read_text()` (`summary.json equal: False`), while all 42 non-wall columns in `raw/track_b_episodes.csv.gz` match (`df1[num_cols].equals(df2[num_cols]) == True`).
- **Technical Explanation:** `summarize_metrics_json` aggregates `"laptop_wall_total_s"` alongside deterministic simulation metrics in `summary/summary.json`. Wall-clock jitter (`~1 ms`) breaks exact `summary.json` hash repeatability (explicitly required at Gate 10: *"two identical smoke runs give identical `summary.json` hashes"*).
- **Contract Impact:** Non-blocking for Gate 4 (`test_phase4` checks non-wall determinism), but conflicts with Gate 10 `summary.json` hash stability if retained in Phase 10.
- **Required Correction:** Exclude `laptop_wall_total_s` from the deterministic hash-checked `summary.json` block (or report wall-clock timing separately under `studies/overhead/`).

### F-3 [LOW] — `experiments/run_all_benchmarks.py` ignores selective `--stages` subsets once all requested stages are classical
- **File & Lines:** `experiments/run_all_benchmarks.py:77–100`
- **Reproducible Example:** Running `python experiments/run_all_benchmarks.py --profile smoke --stages env,traces` executes `run_classical_smoke` (including `trackB` and `aggregate`), ignoring `--stages`.
- **Technical Explanation:** `lines 77–82` only check `requested_stages.issubset(classical_stages)` and never dispatch individual stages separately.
- **Contract Impact:** Optional M1 CLI improvement; `make smoke` runs the full classical M1 sequence as intended.
- **Required Correction:** Honour `requested_stages` gating in `main()` / Phase 10 orchestration.

### F-4 [LOW] — `cohens_dz` returns non-finite `±inf` on constant non-zero paired differences
- **File & Lines:** `src/qrapid/metrics/stats.py:126–127`
- **Reproducible Example:** `cohens_dz([2.0, 2.0, 2.0], [1.0, 1.0, 1.0])` returns `inf`.
- **Technical Explanation:** When `std(d, ddof=1) == 0.0` and `mean(d) != 0.0`, dividing by zero returns `±math.inf`, which causes non-standard `Infinity` tokens if serialized to JSON without guarding.
- **Contract Impact:** Mathematically standard limit, no contract violation (`_validate_1d_finite` rejects `inf` inputs, not this output).
- **Required Correction:** Document `±inf` / `nan` convention for downstream table exporters or clamp/format in `statistics.csv`.

### F-5 [LOW] — NumPy integer scalars (`np.int64`) rejected by strict `isinstance(..., int)` checks
- **File & Lines:** `src/qrapid/solvers/cpsat.py:56–59`, `src/qrapid/solvers/heuristics.py:115,195`, `src/qrapid/metrics/stats.py:48,173`
- **Reproducible Example:** `solve_cpsat(inst, seed=np.int64(5))`, `bootstrap_ci([1.0, 2.0], n_boot=np.int64(100))`, and `reliability_curve([0.0, 1.0], [0, 1], bins=np.int64(5))` raise `ContractError`.
- **Technical Explanation:** Only `solve_cpsat` vs `int`/`bool` uses `isinstance(x, int)` rather than `isinstance(x, (int, np.integer))` (whereas `allocation/costs.py` accepts `(int, np.integer)`).
- **Contract Impact:** Minor ergonomics friction when callers pass `np.random.Generator.integers(...)` outputs directly; no safety compromise (`bool` is still rejected).
- **Required Correction:** Optionally widen `isinstance(x, int)` -> `isinstance(x, (int, np.integer))` (keeping `not isinstance(x, bool)`).

### F-6 [LOW] — `run_classical_s1_episode` re-reads `objective_presets.yaml` every tick
- **File & Lines:** `src/qrapid/baselines/schedulers.py:380–387`
- **Reproducible Example:** Each 120-tick `S1` episode parses `configs/objective_presets.yaml` 120 times (`~0.32 s` per episode, mostly YAML/build overhead). Also `QaaSSimulator` is initialized with `cfg.chance` (`line 369`) while `build_instance` receives preset-derived `chance_cfg` (`line 395`; identical `tau_fid = 0.25` for `S1` `"balanced"`).
- **Technical Explanation:** Caching or hoisting `load_objective_preset` outside the loop removes redundant disk reads and keeps `QaaSSimulator.chance` aligned if other presets are ever tested.
- **Contract Impact:** None for `S1` (all `tau_fid` values match `0.25`).
- **Required Correction:** Cache `load_objective_preset` or resolve once per episode when `preset_name` is constant.

### F-7 [INFO / Expected Trade-off] — Conservative `1e6` rounding & sub-micro-unit objective ties
- **File & Lines:** `src/qrapid/solvers/cpsat.py:106, 114, 121, 131`
- **Reproducible Example:** (i) `global_budget = 1.0` with three options costing `1/3` each is conservatively deferred by CP-SAT (`3 * 333334 > 1000000`) while `greedy` fits all three (`0.3`). (ii) Two options with `raw_cost` `0.1000001` vs `0.1000000` round to identical integer `100000`, picking `[0]` (`gap = 1e-7 > 1e-9` vs `brute_force`).
- **Technical Explanation:** Direct mathematical consequence of `ADR-0003` (`D-5`) conservative `ceil(c * 1e6 - 1e-12)` budget guarantee and `V2 §10.2` integer `×1e6` objective quantization. Properly disclosed in `docs/THREATS_TO_VALIDITY.md` §8.
- **Contract Impact:** Expected trade-off; no fix required.

---

## 5. Future-Phase Isolation & Tag Verification

- **Tags intact:** `gate-0-green` (`8b567329`), `gate-1-green` (`c72d0b15`), `gate-2-green` (`6d57a1dc`), `gate-2-approved` (`5cc6c24c -> 87e9e29a`), `gate-3-green` (`92bc3567 -> 00c72b6f`) are all unchanged. No `gate-4-green` tag exists.
- **Zero-byte future-phase stubs verified untouched (`ls -la`):**
  - `src/qrapid/quantum/`: `ansatz.py`, `decoder.py`, `engines.py`, `qaoa.py`, `resources.py`, `sampling.py`, `vqe.py` (`0 B`)
  - `src/qrapid/envs/`: `circuit_env.py`, `instance_factory.py`, `qaas_env.py` (`0 B`)
  - `src/qrapid/agents/`: `__init__.py`, `circuit_controller.py`, `ddqn.py`, `features.py`, `ppo_train.py`, `rewards.py` (`0 B`)
  - `src/qrapid/raqo/`: `__init__.py`, `orchestrator.py` (`0 B`)
  - `src/qrapid/surrogate/`: `__init__.py`, `features.py`, `perf_model.py`, `recalibrate.py`, `shift.py` (`0 B`)
  - `src/qrapid/api/`: `__init__.py`, `db.py`, `main.py`, `schemas.py` (`0 B`)
  - `src/qrapid/extensions/`: `__init__.py`, `e1_warmstart.py`, `e2_graph_agents.py`, `e3_bargaining.py` (`0 B`)
  - `src/qrapid/tracking/`: `__init__.py`, `mlflow_utils.py` (`0 B`)
  - `experiments/`: `ext_e{1,2,3}.py`, `study_*.py`, `track_a_solver_benchmark.py`, `train_*.py` (`0 B`)
  - `scripts/`: `make_solver_dataset.py`, `verify_no_leakage.py` (`0 B`)

---

## 6. Reproducibility Assessment

- **Strengths:** Explicit `np.random.Generator` / `derive_seed` streams throughout (`SeedSequence`, single-worker deterministic `solve_cpsat` with 32-bit seed fold), deterministic `0.0` classical `dispatch_delay_ticks` preserving exact physics/reward repeatability, SHA-256 `ScenarioTrace` replay, locked `test`/`ood_*` splits, `config_snapshot.yaml` + `env_info.json` + `manifest.json` (`ortools: 9.15.6755`, `scipy: 1.18.1`, `numpy: 2.5.5`, `pandas: 3.1.2`), and bit-for-bit reproducibility verified across repeated `run_classical_smoke` runs for all 42 deterministic `track_b_episodes.csv.gz` columns.
- **Residual Limitation (`F-2`):** `summary/summary.json` currently includes `laptop_wall_total_s`, causing its raw file hash to vary across runs until separated.

---

## 7. Final Recommendation

- **Recommendation:** **`PROCEED`**
- **Rationale:** Every Gate 0–4 acceptance criterion (`63/63` tests), M1 classical `make smoke` pipeline, CP-SAT vs brute-force 500-instance check, statistical/hypervolume math, and Phase 5–12 isolation check passed cleanly under independent verification with zero blocking or high-severity defects. Addressing the two non-blocking `MEDIUM` findings (`F-1`: populate `round_solutions` in `cpsat_window`/`cpsat_full_queue`; `F-2`: exclude `laptop_wall_total_s` from `summary.json`) is recommended cleanly either before tagging `gate-4-green` or prior to Phase 10 evaluation.
- **Reviewer:** Independent Technical Audit (unapproved draft; awaiting human Gate 4 sign-off)
- **Decision:** `PENDING` (`PROCEED` recommended; awaiting human approval)

---

## 8. Post-Review Hardening Update (`F-1`..`F-5`, `F-7`; `F-6` Deferred)

Following the initial audit (`§4`), all requested hardening fixes were implemented cleanly within Phase 4 scope:

1. **`F-1` (`src/qrapid/baselines/schedulers.py`):** Populated per-round `RoundSolution` records (reusing `solvers.fallback._default_telemetry` / `_update_telemetry` and `solvers._common.make_checked_allocation`) for `greedy_window`, `cpsat_window`, and `cpsat_full_queue`. Normal CP-SAT execution logs `FallbackReason.PPO_CLASSICAL_ONLY` and `laptop_wall_s["cpsat"]`; forced/timeout CP-SAT failure logs `FallbackReason.CPSAT_FAILED_GREEDY` and `fallback_rate == 1.0`. Verified in `test_scheduler_round_solutions_fallback_and_smoke_reproducibility`.
2. **`F-2` (`src/qrapid/metrics/tables.py`, `experiments/aggregate_and_plot.py`):** Separated machine-dependent runtime metrics (`laptop_wall_total_s`, `modelled_latency_mean_s`) into `summary/runtime_overhead.json`, leaving `summary/summary.json` and `tables/classical_m1_summary.{csv,tex}` strictly deterministic:
   - **Bit-for-bit reproducible files:** `summary/summary.json`, `tables/classical_m1_summary.csv`, `tables/classical_m1_summary.tex`, `config_snapshot.yaml`, `traces_manifest.json`, and the `42` deterministic outcome/provenance columns of `raw/track_b_episodes.csv.gz`.
   - **Machine-dependent / timestamped telemetry files:** `summary/runtime_overhead.json`, runtime columns (`laptop_wall_total_s`, `laptop_wall_breakdown`, `modelled_latency_mean_s`) inside `raw/track_b_episodes.csv.gz`, and `manifest.json` (`created_utc`).
   - Verified across two consecutive `smoke` runs (`results/m1_smoke_seed0` vs `results/m1_smoke_seed0_verify`):
     - `summary/summary.json` SHA-256: `bc986359d872f250e0d3ae19169416dee3a91f296a1d7a3343f5b8311f80dacf` (identical)
     - `tables/classical_m1_summary.csv` SHA-256: `64088d9d8b2f795c485b043d6943ea662286901e00e0b0d1f0a756f732d43040` (identical)
     - `tables/classical_m1_summary.tex` SHA-256: `7d26ccc5cd7ce0ef0b3372e8574d007c538ced090d4025f294c2041ae4249f1e` (identical)
3. **`F-3` (`experiments/run_all_benchmarks.py`):** Implemented selective execution of `--stages` (`env`, `traces`, `trackB`, `aggregate`) while validating unknown stage names (`ContractError`) and gating unimplemented Phases 5–10 stages (`NotImplementedError`). Verified via `--stages env,traces` test in `tests/integration/test_s1_end_to_end.py`.
4. **`F-4` (`src/qrapid/metrics/stats.py`):** Explicitly documented `cohens_dz` zero-variance behaviour (`0.0` on identical pairs; `±math.inf` on constant non-zero paired differences due to zero within-pair variance, requiring `math.isinf` guards in table/JSON exporters) and added regression coverage in `test_phase4_review_hardening_f4_f5_and_f7`.
5. **`F-5` (`src/qrapid/solvers/_common.py`, `cpsat.py`, `heuristics.py`, `stats.py`):** Added bounded `validate_int_scalar` / `_validate_int_param` accepting Python `int` and NumPy integer scalars (`np.int32`, `np.int64`) while rejecting `bool`, fractional floats, `complex`, negative bounds, and overflowing integers (`10**400 -> ContractError`).
6. **`F-6`:** Intentionally deferred (`objective_presets.yaml` caching unnecessary for correctness).
7. **`F-7` (`tests/test_phase4_classical_solvers.py`, `docs/adr/ADR-0003-phase4-solvers-metrics-contracts.md`, `docs/FINDINGS.md`):** Preserved conservative `ceil(client_cost * 1e6 - 1e-12)` budget rounding and added explicit regression tests for `1/3 + 1/3 + 1/3 <= 1.0` conservative deferral and sub-micro-unit (`<= 5e-7`) integer merging bounded by `<= 0.5 * N * 1e-6` vs `brute_force`.

### Post-Hardening Verification Run

| Command | Observed Outcome |
|---|---|
| `make gate-0` | `7 passed, 58 deselected` (`18.15 s`) |
| `make gate-1` | `6 passed, 59 deselected` (`15.18 s`) |
| `make gate-2` | `20 passed, 45 deselected` (`18.94 s`) |
| `make gate-3` | `15 passed, 50 deselected` (`16.65 s`) |
| `make gate-4` | `11 passed, 54 deselected` (`72.86 s`) |
| `.venv/bin/python -m pytest -q -m "review"` | `6 passed, 59 deselected` (`15.14 s`) |
| `make test` | `65 passed` (`79.94 s`) |
| Consecutive `make smoke` (`seed=0` × 2) | Exited `0`; identical SHA-256 on `summary.json`, `classical_m1_summary.csv`, `classical_m1_summary.tex` |

- **Ready for fresh independent review and human Gate 4 approval** (`gate-4-green` not created; Phase 5–12 stubs remain `0` bytes).
