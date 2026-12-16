# Contract Changes Log

Baseline contracts: `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` §14. Every change requires an ADR in `docs/adr/` and an entry below.

| ID | Date | Phase | Module / Symbol | Change | Linked ADR |
|---|---|---|---|---|---|
| CC-001 | 2026-12-16 | 2 | `qrapid.core.config.Config` | Added optional-with-default fields `refund_fraction: float = 0.5` (`ρ_ref`) and `energy_price: float = 0.10` so §5.4 economic formulas are configurable without hard-coded constants. | ADR-0001 |
| CC-002 | 2026-12-16 | 4 | `qrapid.baselines.schedulers` (`run_scheduler_trace`, `run_scheduler_baseline`) | Extracted `run_scheduler_trace(...) -> dict` for raw tick summaries and updated `run_scheduler_baseline(...) -> EpisodeMetrics` to match §14.11; added 10 provenance fields alongside the 35 §14.12 fields in `EpisodeMetrics`. | ADR-0003 |
| CC-003 | 2026-12-16 | 4 | `qrapid.solvers.cpsat.solve_cpsat`, `qrapid.solvers.fallback.solve_round` | `solve_round` accepts optional `prev_telemetry: SolverTelemetry | None = None` (additive default kwarg); `solve_cpsat` accepts `priority_edf` alias via callers and converts OR-Tools `ImportError` into `SolveResult(status="ERROR")`. | ADR-0003 |