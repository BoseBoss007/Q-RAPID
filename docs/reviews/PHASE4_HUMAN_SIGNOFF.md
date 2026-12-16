# Phase 4 Human Sign-off (Gate 4 / Milestone M1)

- **Project:** Q-RAPID / RAQO
- **Date:** 2026-12-16
- **Approved by:** Project owner (explicit Gate 4 approval of Phase 4 implementation and Milestone M1)
- **Approved Phase 4 Implementation Commit:** `6464adf963989ddd719503a3ef77adcf21369be4` (`phase-4: implement classical solvers, fallback, stats, Pareto, S1, and M1 smoke`)
- **Gate 4 Immutable Annotated Tag:** `gate-4-green` → `e11d6a94f4fc1a72ee6499f7d24e5170f1a7e687` (target: `6464adf963989ddd719503a3ef77adcf21369be4`)
- **Independent Audit Referenced:** `docs/reviews/PHASE4_FINAL_INDEPENDENT_REVIEW.md` (`PROCEED` recommendation; zero `BLOCKING`, `HIGH`, or `MEDIUM` findings)
- **Design & Governance Records:** `docs/reviews/PHASE4_DESIGN_REVIEW.md`, `docs/reviews/PHASE4_INDEPENDENT_REVIEW.md`, `docs/adr/ADR-0003-phase4-solvers-metrics-contracts.md`, `docs/CONTRACT_CHANGES.md` (`CC-002`, `CC-003`), `docs/DEVIATIONS.md` (`DEV-003`, `DEV-004`)
- **Preserved Prior Approvals & Immutable Tags:**
  - `gate-0-green` → `8b56732964b176f173a5d1ab1fade1404841e979`
  - `gate-1-green` → `c72d0b15d7641c5492d79d1b9ce0eda218dee4f6`
  - `gate-2-green` → `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`
  - `gate-2-approved` → `5cc6c24ceff523c63cf30d085865081ee217f4c8` (target: `87e9e29ab7405d068c6590d1cb630b9b550f2a1c`)
  - `gate-3-green` → `92bc3567a665090e818bf81fb6a026486fe4c69c` (target: `00c72b6ffedcf2edc9ff871c9ca5feebff011b91`)

## Approved Phase 4 Scope

- `src/qrapid/solvers/`: `_common.py`, `cpsat.py` (`SolveResult`, `solve_cpsat` with conservative `1e6` budget scaling, 32-bit seed fold, and `ImportError` handling), `heuristics.py` (`greedy`, `local_search`, `random_sampling`, `brute_force`), `fallback.py` (`FallbackReason`, classical and qubit-cap `solve_round` branches with explicit `NotImplementedError` guards on Phase 5/7 live routes).
- `src/qrapid/metrics/`: `stats.py`, `pareto.py` (`pareto_front`, `hypervolume` for `d <= 5`), `collectors.py` (`EpisodeMetrics` 35+10 schema, `SolverMetrics`, calibrated `load_reward_scales`, `compute_joint_reward_tick`), `tables.py` (deterministic `summary.json` / CSV / TeX separation from `runtime_overhead.json`), `plots.py` (headlessly generated M1 PNG/PDF figures).
- `src/qrapid/baselines/schedulers.py`: `run_scheduler_trace(...) -> dict`, `run_scheduler_baseline(...) -> EpisodeMetrics` (`fcfs`, `round_robin`, `best_fit`, `min_min`, `greedy_window`, `cpsat_window`, `cpsat_full_queue`), `run_classical_s1_episode`, per-round `RoundSolution` tracking (`F-1`).
- `experiments/`: classical-only M1 `smoke` runner (`track_b_orchestration.py`, `aggregate_and_plot.py`, `run_all_benchmarks.py` supporting selective `--stages`).
- `tests/`: minimal `D-1` call-site alignment in `tests/test_phase2_simulator.py` without assertion relaxation, `tests/test_phase4_classical_solvers.py`, and `tests/integration/test_s1_end_to_end.py`.

## Accepted Non-Blocking `LOW` Findings (`PHASE4_FINAL_INDEPENDENT_REVIEW.md`)

1. **`R-1` (`experiments/run_all_benchmarks.py:183-194`):** Standalone `--stages aggregate` invocation leaves `trace_set_hash` empty in `manifest.json` (single-invocation `make smoke` populates `trace_set_hash` properly); address in Phase 10 `--resume` orchestration.
2. **`R-2` (`src/qrapid/metrics/stats.py:124-143`):** `cohens_dz` returns `±math.inf` on constant non-zero paired differences; Phase 4 `summary.json` and plots do not call `cohens_dz`, and Phase 10 strict-JSON exporters must guard `math.isinf`.
3. **`R-3` (`src/qrapid/baselines/schedulers.py:448`):** `run_classical_s1_episode` re-reads `configs/objective_presets.yaml` once per tick (`~0.32 s` per episode), with zero correctness or determinism impact (`F-6` deferred).

## Observed Verification Results at Gate 4 (`6464adf`)

- `make gate-0`: 7 passed, 58 deselected (`17.80 s`)
- `make gate-1`: 6 passed, 59 deselected (`15.54 s`)
- `make gate-2`: 20 passed, 45 deselected (`19.69 s`)
- `make gate-3`: 15 passed, 50 deselected (`17.21 s`)
- `make gate-4`: 11 passed, 54 deselected (`72.14 s`)
- `.venv/bin/python -m pytest -q -m "review"`: 6 passed, 59 deselected (`15.43 s`)
- `make test`: 65 passed (`80.00 s`)
- Consecutive `make smoke` (`seed=0` × 2): exited `0`, identical SHA-256 digests for `summary/summary.json` (`bc986359d872f250e0d3ae19169416dee3a91f296a1d7a3343f5b8311f80dacf`), `tables/classical_m1_summary.csv` (`64088d9d8b2f795c485b043d6943ea662286901e00e0b0d1f0a756f732d43040`), and `tables/classical_m1_summary.tex` (`7d26ccc5cd7ce0ef0b3372e8574d007c538ced090d4025f294c2041ae4249f1e`).

## Gate Decision

Phase 4 (Gate 4 / Milestone M1) is **approved** on commit `6464adf963989ddd719503a3ef77adcf21369be4` (`gate-4-green`). Phase 5 (`R2` quantum simulation & VQE) has **not** started and all Phase 5–12 stubs remain `0` bytes until explicit human authorization.
