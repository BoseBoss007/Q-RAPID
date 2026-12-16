# Contract Changes Log

Baseline contracts: `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` §14. Every change requires an ADR in `docs/adr/` and an entry below.

| ID | Date | Phase | Module / Symbol | Change | Linked ADR |
|---|---|---|---|---|---|
| CC-001 | 2026-12-16 | 2 | `qrapid.core.config.Config` | Added optional-with-default fields `refund_fraction: float = 0.5` (`ρ_ref`) and `energy_price: float = 0.10` so §5.4 economic formulas are configurable without hard-coded constants. | ADR-0001 |
