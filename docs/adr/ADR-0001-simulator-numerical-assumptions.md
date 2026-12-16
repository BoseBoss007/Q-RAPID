# ADR-0001: Simulator Numerical Assumptions (`refund_fraction`, `energy_price`, and Normalisation Scales)

- **Status:** accepted
- **Date / Phase / Author:** 2026-12-16 / Phase 2 / Lead Architect Agent
- **Context:**
  `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` §5.3–§5.5 specifies:
  - `Refund_t = ρ_ref · Σ_{executed jobs that violate SLA} client_cost` (§5.4), without a numerical default for `ρ_ref`.
  - `OpCost_t = Σ op_cost_j · exec_s + energy_price · Σ energy` (§5.4), without a numerical default for `energy_price`.
  - `E_ref` (§5.3), `E_scale` (§5.5), `T_ref` (§5.5, §6.2), and `S_P` (§5.5) for cost/energy/latency/profit normalisation.
- **Options Considered:**
  1. Hard-code unconfigured constants inside `QaaSSimulator` and `BackendModel`. Rejected: violates sensitivity-analysis configurability and obscures modelling assumptions.
  2. Expose `refund_fraction` (`ρ_ref`) and `energy_price` as top-level configurable fields on `Config` (`configs/default.yaml`) with documented experimental defaults, and derive/calibrate `T_ref`, `S_P`, `E_ref`, `E_scale`, and `λ_base` transparently in `calibration.json` via `calibrate_arrival_rate` and `calibrate_profit_scale`.
- **Decision:**
  1. Add `refund_fraction: float = 0.5` and `energy_price: float = 0.10` to `Config` (`src/qrapid/core/config.py`) and `configs/default.yaml`. Both are explicitly labelled as **experimental modelling assumptions** (not prescribed by V2) and remain trivial to vary in sensitivity studies.
  2. Derive `T_ref = (budgets[2].max_evals * t_eval_model) / TICK_SECONDS` (`≈ 4.06` ticks under default budget level 2 and `opt_device_timing`).
  3. Calibrate `S_P` (FCFS revenue scale in `steady`), `E_ref` (median per-job execution energy in `steady`), and `E_scale` (per-tick execution energy scale in `steady`) alongside `λ_base` in `scripts/calibrate_timing.py` / `calibration.json`.
  4. Set `job_mix.depth_median = 75.0` (with `depth_sigma = 0.55`, clipped to `[10, 300]`) and calibrated `arrival_rate_base = 2.0` in `configs/scenarios/*.yaml` (§7.3 leaves `depth` LogNormal location/scale to `configs/scenarios/*.yaml`) so Gate 2 † calibration targets (`steady` FCFS utilisation `∈ [0.6, 0.8]` and arrival eligibility fraction `∈ [0.7, 0.95]`) are met without altering test thresholds.
- **Consequences:**
  - `Config` gains two optional-with-default fields (`refund_fraction=0.5`, `energy_price=0.10`), preserving full backward compatibility with configs omitting them.
  - Logged in `docs/CONTRACT_CHANGES.md` and `docs/DEVIATIONS.md`.
- **Verification:** Verified via `Gate 1` config round-trip tests and `Gate 2` simulator accounting invariants (`Profit_t = Revenue_t - OpCost_t - ProvCost_t - Refund_t`) and calibration assertions.
