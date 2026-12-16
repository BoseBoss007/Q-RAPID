# Findings Log

Unexpected measurements, calibration results, soft-test records, and empirical observations are logged here without cherry-picking.

## Phase 0: Environment Verification & Calibration (2026-12-16)

- **Environment:** Python `3.12.14` (`arm64`, macOS `27.3`), installed via Homebrew (`python@3.12`). All 21 candidate dependency pins in `requirements.candidate.txt` plus `pytest==9.2.0` installed cleanly with `pip check` reporting zero broken requirements and zero pin relaxations.
- **Native arm64 binary:** `pennylane_lightning/lightning_qubit_ops.cpython-312-darwin.so` verified as `Mach-O 64-bit bundle arm64`.
- **Timing calibration (`calibration.json`):**
  - `n=6` (22 gates): NumPy tensordot `0.094 ms`, PennyLane `default.qubit` `0.984 ms`, `lightning.qubit` `0.464 ms`, `backprop` `2.520 ms`.
  - `n=9` (34 gates): NumPy tensordot `0.180 ms`, PennyLane `default.qubit` `1.601 ms`, `lightning.qubit` `0.649 ms`, `backprop` `4.056 ms`.
  - `n=12` (46 gates): NumPy tensordot `0.587 ms`, PennyLane `default.qubit` `3.417 ms`, `lightning.qubit` `0.889 ms`, `backprop` `7.287 ms`.
  - `n=14` (54 gates): NumPy tensordot `1.504 ms`, PennyLane `default.qubit` `5.217 ms`, `lightning.qubit` `1.347 ms`, `backprop` `14.070 ms`.
- **Memory calibration (`calibration.json`, `g=24`):**
  - Baseline Python+Torch process RSS: `~286.6 MiB`.
  - `numpy` mode at `n=14`: peak RSS `286.80 MiB` (`delta = 0.016 MiB` vs analytical model `1.34 MiB`), comfortably below `MEM_CEILING_MB = 512 MiB`.
  - `pennylane_backprop` mode: importing PennyLane + PyTorch autograd overhead adds a ~`120 MiB` step baseline (`406.6 MiB`–`409.6 MiB` peak across `n=6..14`); incremental RSS growth from `n=6` (`407.38 MiB`) to `n=14` (`409.56 MiB`) is `~2.19 MiB` (model estimate `7.59 MiB`), well within the `512 MiB` ceiling.
- **DDQN runtime projection:** At `~170` evaluations/episode at `n=12`, estimated episode time is `~0.15 s`, putting `3,000` episodes at `~7.5 min` on a single worker.
- **Note:** `simulator_calibration` (`lambda_base`, `profit_scale_S_P`) remains `pending_phase_2_simulator` until Phase 2 implements `QaaSSimulator`.

## Phase 2: Simulator & Calibration Findings (2026-12-16)

- **Active-execution provisioning invariant:** During Gate 2 testing, `FixedProvisioner` initially allowed de-provisioning a backend while an already-dispatched job was still executing, causing `busy_slot_ticks > prov_slot_ticks` (`3.886 > 3.0` at tick 4). Enforcing in `QaaSSimulator.apply_provisioning` that any backend with in-flight executing jobs remains provisioned until completion guarantees `0 <= busy_slot_ticks <= prov_slot_ticks` and accurate provisioning cost accounting.
- **Steady calibration (`calibration.json`, `configs/scenarios/steady.yaml`):**
  - Calibrated `arrival_rate_base` (`λ_base`) = `1.85` jobs/tick (`depth_median = 75.0`).
  - Measured `steady_fcfs_utilisation` = `0.6989` (Gate 2 † target `[0.6, 0.8]`).
  - Measured `steady_eligible_arrival_frac` = `0.9397` (Gate 2 † target `[0.7, 0.95]`).
  - Measured `profit_scale_S_P` = `58.267` (`median_all_ticks` across `steady` FCFS runs; `mean_revenue_per_tick = 90.378`).
  - Measured `E_ref` = `58.058`, `E_scale` = `70.196`, derived `T_ref` = `4.06` ticks (`budgets[2].max_evals * t_eval_model / 60`).
- **Editable install macOS note:** `.venv` directory carries the macOS `UF_HIDDEN` file flag, causing Python 3.12's `site.py` to skip `.pth` files inside `.venv/lib/python3.12/site-packages/`; `pytest.ini` sets `pythonpath = src` so `make test` and `make gate-*` resolve `qrapid` directly.

## Phase 2 Post-Review Calibration & Resolution Measurements (2026-12-16)

- **Post-ADR-0002 steady calibration (`calibration.json`):** `lambda_base = 1.85`, `steady_fcfs_utilisation = 0.6986`, `steady_eligible_arrival_frac = 0.9310`, `profit_scale_S_P = 61.277` (`median_all_ticks`; `mean_revenue_per_tick = 90.963`), `E_scale = 71.498`, `E_ref = 58.505`, `T_ref = 4.06`.
- **20-trace chance-constraint calibration probe (`mixed` scenario, `val` split, `seeds = 1000..1019`, FCFS + `FixedProvisioner(level=1)`):**
  - `ChanceConfig(enabled=True, tau=0.25)`: `n_traces = 20`, `n_dispatched = 3001`, `mean_pred = 0.0182`, `mean_realised = 0.0243` (`95% Wilson CI: [0.0194, 0.0305]`), `Brier = 0.0212`.
  - `ChanceConfig(enabled=False)`: `n_traces = 20`, `n_dispatched = 4050`, `mean_pred = 0.5767`, `mean_realised = 0.5684` (`95% Wilson CI: [0.5531, 0.5836]`), `Brier = 0.0235`.
  - Note: this 20-trace val probe validates dispatched-job `p_viol` calibration and risk filtering under FCFS; full statistical calibration curves and Brier evaluation across all systems occur in Phase 10 (§16.8).

## Phase 3 Pre-Implementation Review (R1): `E_ref` & Slack-Mode Limitations (2026-12-16)

- **Approved Phase 2 baseline & immutable tag:** Baseline commit `87e9e29ab7405d068c6590d1cb630b9b550f2a1c` tagged as `gate-2-approved` (`gate-2-green` preserved at `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`), with supplementary R1 human sign-off recorded in `docs/reviews/R1_SUPPLEMENTARY_HUMAN_SIGNOFF.md`.

- **`E_ref` provenance and scope (`calibration.json`):** `E_ref = 58.504893162803455` (`status = "calibrated_phase_2"`) is the median across 5 `steady` train traces (`seeds = 100..104`, `lambda_base = 1.85`, `depth_median = 75.0`) of within-run median completed-job energy `(end_tick - start_tick) * 60.0 * energy_per_s` on `catalog_default.yaml` under `FixedProvisioner(level=1)` and `FCFS`. Units are synthetic model energy units (`exec_s * energy_per_s`), not physical SI units. `E_ref` is not universal across altered catalogues or workloads and must not be hardcoded.
- **Exploratory pre-Phase-3 slack-mode checks (non-gate, standalone arithmetic while `src/qrapid/quantum/qubo.py` is 0 bytes):**
  - *Single-flip descent failure at `κ_A = κ_B = 2.0`:* Constructed and verified a `q = 2` strict 1-flip infeasible local minimum (`n = 7`, `x_trap = [1, 1, 0, 0, 0, 0, 0]`, `E = 2.0`, all 7 neighbors `∈ [4.0, 10.0]` vs global min `0.0`) and two `q = 1` 1-flip infeasible plateaus (`n = 5`, `E = 2.0`, all 5 neighbors `≥ 2.0`).
  - *Conditional global-optimum failure modes at `κ = 2.0`:* Constructed and verified an 11-qubit `allow_defer = False` chain counterexample (`best_feasible_obj = 3.0` vs infeasible `global_min_E = 2.0`), plus `global_budget_mode = "decoder"` violation where QUBO omits `global_budget`.
  - *500-trial exploratory sweeps (independent `np.random.default_rng(123)` per sweep, `n_jobs ∈ {2,3}`, `n_b ∈ {1,2}`, `Q_j ∈ {1..3}`, `q_i ∈ {1..2}`, `n ≤ 13`, `global_budget = None`):* `allow_defer=True, κ=2.0`: `500/500` feasible, `0` failures; `allow_defer=True, κ=1.5`: `500/500` feasible, `0` failures; `allow_defer=True, κ=1.0`: `500/500` feasible, `44` failures; `allow_defer=False, κ=2.0`: `186/500` feasible, `0` random failures (requiring targeted chain counterexamples like the 11-qubit instance). These exploratory checks are non-gating and do **not** replace the planned Phase 3 / Gate 3 test suite.

## Phase 3: Production QUBO, Ising, and Gate 3 Empirical Findings (2026-12-16)

- **Production Gate 3 verification (`tests/test_phase3_allocation_qubo_ising.py`, `make gate-3`):** `10 passed` in `3.14 s` — covering §5.3 signed-profit & `E_ref` policy, §7.4/§5.2 `eligible_options` pruning (`≤ 3`), production `QuboBuilder`/`qubo_to_ising` on G-A..G-D (`< 1e-12`), `(Q_j=5, q=[2,2,2])` and Safeguard 2 rejection (`ContractError` when `capacity_mode="pairwise"` on inexact backends), 200 reference QUBO & `2^n` one-hot checks (`< 1e-12`), 500 `capacity_pairwise_is_exact` subset checks & `Q_j ∈ {1..7}` slack checks, 200 decoder equivalence checks, 500 `brute_force_oracle == CP-SAT` comparisons (`< 1e-9`), 500 pairwise + 500 slack instances across `κ ∈ {1.5, 2.0, 4.0, 8.0}`, `κ = 0.5` negative control, `q=2` strict trap / `q=1` plateau / `allow_defer=False` / `global_budget` / `tune_penalties` checks, 200 Ising + 200 random `Q` equivalence checks (`< 1e-9`) with LSB-first & spin-flip negative controls, and 1,000 random `build_instance` queue cap checks including slack bits.
- **Production slack-mode landscape & penalty-tuning probe (reproducible via `.venv/bin/python scripts/probe_phase3_slack_traps.py`; `seed=707`, 500 slack instances `n ≤ 12` satisfying assumptions 1–6):**
  - Global feasible-optimum failures: `105/500` at `κ = 1.0`, vs `0/500` across `κ ∈ {1.5, 2.0, 4.0, 8.0}` (empirically matching the conditional multi-bit proof).
  - Single-flip local traps at `κ = 2.0`: **`315/500` (`63.0%`)** of instances contained strict 1-flip infeasible local minima (`819` trap states total) and **`195/500` (`39.0%`)** contained 1-flip infeasible plateaus — confirming high trap density for 1-flip / uncoupled variational updates even when global optimality holds.
- **Unencoded `global_budget` probe (`.venv/bin/python scripts/probe_phase3_slack_traps.py`; `seed=808`, 200 slack instances with `global_budget ∈ [5, 25]`):** **`80/200` (`40.0%`)** had infeasible QUBO global minima at `κ = 2.0`, and `tune_penalties` (`κ_max = 16.0`) returned `tuned=False` on all `80` (`120/200` tuned at `κ = 2.0`), confirming `global_budget_mode="decoder"` failures cannot be resolved by penalty scaling.
- **Phase 3 review hardening (`phase-3-review`):** Addressed all findings F-1 through F-7 from `docs/reviews/PHASE3_INDEPENDENT_REVIEW.md` — strict pre-cast 1D exact-binary validation in `QuboProblem.decode()`, finite non-negative non-bool `global_budget` validation across `build_instance`/`QuboBuilder`/`check_allocation`/`feasible_mask_bits`, strict upper-triangular `Q` validation in `qubo_to_ising()`, strict integer validation without silent `int64` truncation in `allocation/feasibility.py`, `ContractError` on invalid `slots_by_backend` in `raw_cost_matrix()`, standalone script `scripts/probe_phase3_slack_traps.py`, and adversarial Gate 3 regression tests (`Q_j=0`, empty/malformed instances, mixed-mode layout, `c_max < 1e-6`, forced `pairwise` inside `build_instance`).

## Phase 4: Classical Solvers, Statistics & M1 Classical Smoke (2026-12-16)

- **OR-Tools 32-bit `random_seed` interface quirk (real bug caught & resolved):** `qrapid.core.seeding.derive_seed` returns a 64-bit unsigned integer (`sha256` prefix), whereas OR-Tools `SatParameters.random_seed` accepts only signed 32-bit C++ `int` (`TypeError: incompatible function arguments` when `seed >= 2^31`). `solve_cpsat` now folds `seed` deterministically via `int(seed) & 0x7FFFFFFF`, eliminating silent fallback triggers on derived seeds.
- **500-instance CP-SAT vs brute-force equivalence:** Across 500 random feasible instances (`n <= 14`, covering pairwise/slack capacity, `allow_defer ∈ {True, False}`, and active/inactive `global_budget`), `solve_cpsat` matched `brute_force(qp)` within `1e-9` on `500/500` instances under conservative `×1e6` integer budget rounding (`ADR-0003`).
- **M1 `smoke` benchmark run (`val` split, 6 scenario families, 1 config/family, `seed=0`, non-inferential sanity check):**
  - `min_min`: `joint_reward = -0.1194`, `sla_real_rate = 0.7512`, `profit = 4599.42`, `utilisation = 0.6675`.
  - `cpsat_full_queue`: `joint_reward = -0.1536`, `sla_real_rate = 0.7042`, `profit = 4685.80`, `utilisation = 0.6795` (mean `laptop_wall_total_s = 1.8962 s`).
  - `S1` (`HeuristicOrchestrator`, `edf` + `balanced` + `classical`): `joint_reward = -0.2075`, `sla_real_rate = 0.7188`, `profit = 4213.40`, `utilisation = 0.5737`, `fallback_rate = 0.0` (mean `0.3227 s`).
  - `cpsat_window` (`fcfs` + `balanced` + `<= 4` jobs): `joint_reward = -0.2901`, `sla_real_rate = 0.6190`, `profit = 3841.87`, `utilisation = 0.5590` (illustrating the cost of myopic 14-qubit windowing + `fcfs` ordering relative to `cpsat_full_queue` and `S1`'s `edf` ordering).
  - *Note:* `smoke` contains only 6 validation traces per system and is a descriptive M1 pipeline sanity check only, not an inferential comparison.
- **Post-review Phase 4 hardening (`F-1`..`F-5`, `F-7`):**
  - `run_scheduler_trace` (`cpsat_window`, `cpsat_full_queue`, `greedy_window`) now logs per-round `RoundSolution` objects so `fallback_rate`, `fallback_by_reason`, and `laptop_wall_breakdown["cpsat"]` are preserved accurately.
  - `summary/summary.json` and `tables/classical_m1_summary.{csv,tex}` now exclude machine-dependent wall-clock columns (`laptop_wall_total_s`, `modelled_latency_mean_s`, moved to `summary/runtime_overhead.json`) and are verified bit-for-bit identical across consecutive `smoke` runs.
  - Verified conservative `ceil(client_cost * 1e6 - 1e-12)` budget rounding never relaxes `global_budget` (rejecting exact non-representable sums like `1/3 + 1/3 + 1/3 <= 1.0` where scaled sums exceed `floor(B * 1e6 + 1e-12)`), and quantified sub-micro-unit `round(raw_cost * 1e6)` merging as strictly `<= 0.5 * N * 1e-6` relative to unscaled float64 `brute_force`.

## Phase 5: Quantum Simulation, Policy A Routing & Track-A Measurements (2026-12-16)
- **Level-1 vs Level-2 50-case validation (`n in {4, 6}`, `p1q=0.001, p2q=0.02, p_ro=0.01`):** mean TV = `0.0489`, max TV = `0.1131`, mean |Δp_alloc_feas| (`n=4`) = `0.0020` (expected discrepancy recorded per §14.7). <!-- l1_vs_l2_50_case -->
- **Gate 5 `n=14` calibration check (`FastSimEngine`):** measured `2.065 ms/eval` (Phase 0 ref `1.504 ms/eval`, ratio `1.37x`), process peak RSS `491.55 MiB` (est delta `1.34 MiB`, delta observed `0.00 MiB`, ceiling `512 MiB`). <!-- n14_soft_calib -->
- **Track-A `smoke` benchmark validation (`val` split, `A1_tiny..A5_tight` × 10 instances × 14 methods × `budget=1` × `noise_levels=(0, 1)` on `line`, `seed=0`, `1,400` runs × 2 consecutive runs in `~123 s`/run):**
  - Bit-for-bit identical SHA-256 across consecutive runs: `summary.json = 9eaca4ffe409908b4e91274bbbc53c3e7371bcaf1d3f131ea2c8d6de2fc7441a`, `config_snapshot.yaml = fe83b113c17bf62104344aedb70e614e3bdab927a07835a208599b254e633ca9`.
  - Observed `smoke` means (`100` runs/method across ideal + L1 noise): `vqe_fixed_hea_L2` (`feas=0.99, p_alloc_feas=0.6784, p_qubo_consistent=0.6303, norm_gap=0.1358, n_2q=21.6`), `vqe_fixed_hea_onehot_L2` (`feas=1.00, p_alloc_feas=0.3773, p_qubo_consistent=0.2931, norm_gap=0.00022, n_2q=33.8`), `vqe_fixed_hea_onehot_L3` (`feas=1.00, p_alloc_feas=0.3556, norm_gap=0.0, n_2q=44.6`), `qaoa_p1/p2/p3` (`p_alloc_feas=0.0608/0.0811/0.0975, norm_gap=0.0358/0.0350/0.0384, Policy A n_2q=172.8/373.8/579.6`), `qaoa_xy_p1/p2` (`p_alloc_feas=0.4185/0.4016, p_qubo_consistent=0.3473/0.3354, norm_gap=0.00018/0.00303, Policy A n_2q=278.8/664.2`). These `smoke` measurements validate Policy A routing cost visibility and deterministic reproducibility without claiming hardware advantage. <!-- track_a_smoke_val -->
