# Deviation Log

Every departure from `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` MUST be recorded here.

| ID | Date | Phase | Plan Section | Deviation | Reason | Impact on Results / Claims | Linked ADR | Approved By |
|---|---|---|---|---|---|---|---|---|
| DEV-001 | 2026-12-16 | 2 | §5.4, §14.14 | Added configurable `refund_fraction: float = 0.5` (`ρ_ref`) and `energy_price: float = 0.10` to `Config` and `configs/default.yaml`. | V2 §5.4 states `ρ_ref` and `energy_price` symbolically without numerical defaults; hard-coding them would prevent sensitivity analysis. | Experimental modelling assumptions; profit/op-cost magnitudes depend on these defaults and are sensitivity-configurable. | ADR-0001 | Project owner (2026-12-16) |
| DEV-002 | 2026-12-16 | 2 | §5.2, §6.2, §7.7, §8.2 | Adopted §8.2 fidelity formula (`n_1q`, `κ_g * ρ_j * n_2q`) over §5.2 summary (`n_1q * ρ_j`); defined `d_ref=100` reference circuit (`n1=390, n2=105`); used nominal `price_mult=1.0` in expiry check; modelled hidden external load with per-slot `_ext_slot_free_at` and mean-corrected lognormal `ext_dur_mean`. | Reconcile internal §5.2/§8.2 discrepancy, remove unjustified `0.5` expiry price factor, align `to_backend_obs` with §6.2, and eliminate multi-slot external backlog double-counting. | Eliminates structural planning bias and multi-slot queue distortion; `d_ref=100` and nominal expiry budget check documented as explicit modelling choices. | ADR-0002 | Project owner (2026-12-16) |
