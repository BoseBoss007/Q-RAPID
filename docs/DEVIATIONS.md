# Deviation Log

Every departure from `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` MUST be recorded here.

| ID | Date | Phase | Plan Section | Deviation | Reason | Impact on Results / Claims | Linked ADR | Approved By |
|---|---|---|---|---|---|---|---|---|
| DEV-001 | 2026-12-16 | 2 | §5.4, §14.14 | Added configurable `refund_fraction: float = 0.5` (`ρ_ref`) and `energy_price: float = 0.10` to `Config` and `configs/default.yaml`. | V2 §5.4 states `ρ_ref` and `energy_price` symbolically without numerical defaults; hard-coding them would prevent sensitivity analysis. | Experimental modelling assumptions; profit/op-cost magnitudes depend on these defaults and are sensitivity-configurable. | ADR-0001 | pending-human-review |
