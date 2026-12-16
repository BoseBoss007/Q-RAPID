# Phase 4 Final Independent Technical Audit (Post Review-Fix Pass)

- **Project:** Q-RAPID / RAQO
- **Baseline:** `18c630b86a308c09df9ad09d932d71045d7ea36d` (`docs: record human Gate 3 approval for b5c96ad`)
- **Audit Scope:** Fresh, read-only second technical audit of the complete post-hardening Phase 4 working tree (`F-1` through `F-7`)
- **Date:** 2026-12-16
- **Final Recommendation:** **`PROCEED`** (zero `BLOCKING`, zero `HIGH`, zero `MEDIUM` findings remain)

---

## 1. Repository State, Diff Audit, Tags & Future-Phase Isolation

- **Branch / HEAD:** `main` at `18c630b86a308c09df9ad09d932d71045d7ea36d`.
- **Working-tree diff (`git diff 18c630b --stat`):** `20` modified tracked files (`+2646/-27` lines) plus `7` untracked files (`ADR-0003`, `PHASE4_DESIGN_REVIEW.md`, `PHASE4_INDEPENDENT_REVIEW.md`, `PHASE4_FINAL_INDEPENDENT_REVIEW.md`, `src/qrapid/solvers/_common.py`, `tests/test_phase4_classical_solvers.py`, `tests/integration/test_s1_end_to_end.py`).
- **Historical tags intact:**
  - `gate-0-green` -> `8b56732964b176f173a5d1ab1fade1404841e979`
  - `gate-1-green` -> `c72d0b15d7641c5492d79d1b9ce0eda218dee4f6`
  - `gate-2-green` -> `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`
  - `gate-2-approved` -> `5cc6c24ceff523c63cf30d085865081ee217f4c8` (target `87e9e29ab7405d068c6590d1cb630b9b550f2a1c`)
  - `gate-3-green` -> `92bc3567a665090e818bf81fb6a026486fe4c69c` (target `00c72b6ffedcf2edc9ff871c9ca5feebff011b91`)
  - No `gate-4-green` tag exists.
- **Gate 2 invariant check:** Diff of `tests/test_phase2_simulator.py` confirms only the two `D-1` call sites were adjusted (`run_scheduler_trace` + `run_scheduler_baseline -> EpisodeMetrics`), preserving every Gate 2 invariant without relaxation.
- **Phase 5–12 isolation verified (`ls -la`):** All future-phase stubs (`src/qrapid/quantum/{ansatz,decoder,engines,qaoa,resources,sampling,vqe}.py`, `src/qrapid/envs/{circuit_env,instance_factory,qaas_env}.py`, `src/qrapid/agents/{__init__,circuit_controller,ddqn,features,ppo_train,rewards}.py`, `src/qrapid/raqo/orchestrator.py`, `src/qrapid/surrogate/{features,perf_model,recalibrate,shift}.py`, `src/qrapid/api/{db,main,schemas}.py`, `src/qrapid/extensions/{e1_warmstart,e2_graph_agents,e3_bargaining}.py`, `src/qrapid/tracking/mlflow_utils.py`, `scripts/{make_solver_dataset,verify_no_leakage}.py`, and unused `experiments/*.py`) remain strictly `0` bytes.

---

## 2. Fresh Execution of All Eight Verification Commands

Executed independently after all F-1..F-7 edits on Python `3.12.14` (macOS `arm64`):

| Command | Freshly Observed Result |
|---|---|
| `make gate-0` | `7 passed, 58 deselected in 17.80s` |
| `make gate-1` | `6 passed, 59 deselected in 15.54s` |
| `make gate-2` | `20 passed, 45 deselected in 19.69s` |
| `make gate-3` | `15 passed, 50 deselected in 17.21s` |
| `make gate-4` | `11 passed, 54 deselected in 72.14s` |
| `.venv/bin/python -m pytest -q -m "review"` | `6 passed, 59 deselected in 15.43s` |
| `make test` | `65 passed in 80.00s` |
| `make smoke` + consecutive `smoke --seed 0` | Exited `0` on both runs |

**Consecutive smoke SHA-256 verification (`m1_smoke_seed0` vs `m1_smoke_audit2`):**
- `summary/summary.json`: `bc986359d872f250e0d3ae19169416dee3a91f296a1d7a3343f5b8311f80dacf` (exact match)
- `tables/classical_m1_summary.csv`: `64088d9d8b2f795c485b043d6943ea662286901e00e0b0d1f0a756f732d43040` (exact match)
- `tables/classical_m1_summary.tex`: `7d26ccc5cd7ce0ef0b3372e8574d007c538ced090d4025f294c2041ae4249f1e` (exact match)
- `summary/runtime_overhead.json` exists separately (`4519 B`), isolating `laptop_wall_total_s` and `modelled_latency_mean_s` from deterministic artefacts.

---

## 3. Audit Verification of Focus Areas 1–10

1. **Focus 1 — Scheduler fallback accounting (`src/qrapid/baselines/schedulers.py:221-329`):**
   - Independently verified on `mixed` (`seed=91`): `greedy_window` emitted `119` rounds (`fallback_rate=0.0`, `{'none': 119}`, `cpsat=0.0`); `cpsat_window` emitted `119` rounds (`fallback_rate=0.0`, `{'ppo_classical_only': 119}`, `cpsat=0.0644 s`); `cpsat_full_queue` emitted `119` rounds (`fallback_rate=0.0`, `{'ppo_classical_only': 119}`, `cpsat=0.0823 s`). Forced timeout test in `tests/integration/test_s1_end_to_end.py` confirms `fallback_rate == 1.0`, `'cpsat_failed_use_greedy'`, and profit equality with `greedy_window`.
2. **Focus 2 — Output separation (`src/qrapid/metrics/tables.py:11-166`, `experiments/aggregate_and_plot.py:46-56`):**
   - Verified `DETERMINISTIC_SUMMARY_METRICS` excludes runtime fields while `RUNTIME_TELEMETRY_METRICS` writes `summary/runtime_overhead.json`, yielding bit-identical hashes above.
3. **Focus 3 — Selective `--stages` & error handling (`experiments/run_all_benchmarks.py:145-245`):**
   - Tested independently in temporary directories: `--stages bogus` raises `ContractError`; `--stages trackA` raises `NotImplementedError`; standalone `--stages aggregate` without prior CSV raises `FileNotFoundError`; sequential `--stages env,traces` -> `--stages trackB` -> `--stages aggregate` completes and emits `summary/summary.json`. See residual `LOW` Finding `R-1`.
4. **Focus 4 — `cohens_dz` constant-pair `±inf` downstream paths (`src/qrapid/metrics/stats.py:124-143`):**
   - `cohens_dz([2,2,2], [1,1,1]) == inf`, `[1,1,1],[2,2,2] == -inf`, identical pairs `== 0.0`.
   - Checked downstream exporters: Phase 4 `summarize_metrics_json` and `plot_classical_m1_suite` do not invoke `cohens_dz`, so Phase 4 JSON/plots are unaffected. Independently confirmed `pandas.DataFrame.to_csv` serializes `'inf'`, while `json.dumps({"cohens_dz": inf}, allow_nan=False)` raises `ValueError: Out of range float values are not JSON compliant: inf`. See residual `LOW` Finding `R-2`.
5. **Focus 5 — NumPy integer compatibility (`src/qrapid/solvers/_common.py:24-37`, `cpsat.py:57-58`, `heuristics.py:116,196`, `stats.py:15-27`):**
   - Verified `np.int32`/`np.int64` acceptance and strict `ContractError` rejection of `bool`, fractional float, `complex`, negative out-of-range values, and `10**400`.
6. **Focus 6 — CP-SAT vs brute-force decimal & quantization bounds (`src/qrapid/solvers/cpsat.py:106-132`):**
   - Tested independently across `50` generated 3-job/2-backend tiny instances with random `< 4e-7` per-option perturbations: `max_gap = 7.652e-07`, strictly within theoretical `0.5 * 3 * 1e-6 = 1.500e-06` (`0` bound violations). Conservative `ceil(1/3 * 1e6 - 1e-12)` vs `floor(1.0 * 1e6 + 1e-12)` defers 1 job (`feasible=True`) and never relaxes `global_budget`.
7. **Focus 7–9 — Mathematical contracts, Gate 2 invariants, Phase 5–12 isolation:**
   - All `65/65` tests, `EpisodeMetrics` 35+10 schema, conservative budget verification via `check_allocation`, `solve_round` `NotImplementedError` guards on live quantum/surrogate routes, `d <= 5` hypervolume exactness, and zero-byte stubs verified clean.
8. **Focus 10 — `F-6` non-blocking confirmation:**
   - Verified `load_objective_preset` per-tick read (`schedulers.py:448`) is functionally deterministic and non-blocking (`~0.32 s` per `S1` episode).

---

## 4. Remaining Findings (All Non-Blocking `LOW` / `INFO`)

### R-1 [LOW] — Standalone `--stages aggregate` run omits `trace_set_hash` in `manifest.json`
- **File & Line:** `experiments/run_all_benchmarks.py:183-194`
- **Reproducible Evidence:** Running `--stages env,traces`, then `--stages trackB`, then `--stages aggregate` produces `traces_manifest.json` in `out_dir`, but `aggregate` passes `trace_hashes=[]` to `aggregate_classical_m1` because `traces` and `trackB` did not run in the same process. Single-invocation `make smoke` populates `trace_set_hash` properly.
- **Contract Violation:** None for Gate 4 or single-command M1 `make smoke`; relevant only when Phase 10 implements `--resume` across split CLI stage calls.

### R-2 [LOW] — Strict-JSON (`allow_nan=False`) serialization fails if `cohens_dz` returns `±inf`
- **File & Line:** `src/qrapid/metrics/stats.py:124-143`
- **Reproducible Evidence:** `json.dumps({"cohens_dz": cohens_dz([2.0, 2.0], [1.0, 1.0])}, allow_nan=False)` raises `ValueError: Out of range float values are not JSON compliant: inf` (whereas `pandas.to_csv` writes `"inf"`).
- **Contract Violation:** None (behaviour is explicitly documented in `cohens_dz` docstring and `ADR-0003`, and `cohens_dz` is not serialized into Phase 4 `summary.json`). Future Phase 10 exporters (`aggregate_and_plot.py`) should format `±inf` explicitly as `"inf"`/`null` before strict JSON writes.

### R-3 [LOW / F-6 Confirmed Non-Blocking] — Repeated YAML preset parsing in `run_classical_s1_episode`
- **File & Line:** `src/qrapid/baselines/schedulers.py:448`
- **Evidence:** Parses `configs/objective_presets.yaml` once per tick (`120` reads per episode; `~0.32 s` total episode time). Zero correctness or determinism impact.

---

## 5. Gate 4 Suitability & Final Recommendation

All `BLOCKING`, `HIGH`, and `MEDIUM` defects from the first audit (`F-1` through `F-5`, `F-7`) are resolved cleanly and verified by regression tests and two consecutive `make smoke` runs with matching SHA-256 digests. The remaining three items (`R-1`, `R-2`, `R-3`) are minor, non-blocking `LOW` edge cases with zero impact on Gate 4 invariants, M1 deliverables, or mathematical guarantees, and are acceptable to defer cleanly to Phase 10 polish.

- **Final Recommendation:** **`PROCEED`** (recommended for human Gate 4 approval and subsequent M1 tagging/commit upon sign-off)
- **Reviewer:** Second Independent Technical Audit (awaiting human Gate 4 approval)
- **Decision:** `PENDING` (`PROCEED` recommended)
