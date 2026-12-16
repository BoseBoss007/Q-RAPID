# ADR-0002: Phase 2 Review Resolutions (Reference Circuit, Fidelity Convention, Expiry, and External Backlog)

- **Status:** accepted
- **Date / Phase / Author:** 2026-12-16 / Phase 2 (Post-Gate-2 Review) / Lead Architect Agent
- **Context:**
  Independent review of the Phase 2 implementation identified four modelling and specification issues:
  1. `BackendModel.to_backend_obs()` used `d_ref = 50` instead of the depth-100 reference circuit specified in V2 §6.2.
  2. V2 §5.2 (`(1-p1q)^{n_1q * ρ_j} (1-p2q)^{n_2q * ρ_j}`) and V2 §8.2 (`(1-p1q)^{n_1q} (1-p2q)^{κ_g * ρ_j * n_2q}`) differ on whether `ρ_j` scales `n_1q` and whether `κ_g` is included.
  3. `QaaSSimulator._can_finish_before_deadline_if_idle()` applied an undocumented `0.5` multiplier to `price_per_s` (`min_cost = min_exec_s * spec.price_per_s * 0.5`).
  4. `BackendModel` drained scalar `ext_backlog_ticks` at rate `1.0` regardless of `spec.slots` and added `ext_backlog_ticks` on top of `slot_free_at` in `commit()`, double-counting external backlog across concurrent and sequential jobs.

- **Decisions:**
  1. **Reference circuit (§6.2, §7.3):** Set `REF_CIRCUIT_N = 6`, `REF_CIRCUIT_DEPTH = 100`, `REF_CIRCUIT_F2Q = 0.35` (exact midpoint of §7.3 `U(0.2, 0.5)`), `REF_CIRCUIT_N2Q = 105`, `REF_CIRCUIT_N1Q = 390` (`390 + 2*105 = 600 = 6 * 100`), `REF_CIRCUIT_SHOTS = 4096`.
  2. **Normative fidelity equation (§8.2):** Adopt §8.2 (`(1 - p1q)^{n_1q} * (1 - p2q)^{κ_g * ρ_j * n_2q} * (1 - p_ro)^{n_i} * D_j(depth)`) as the single normative equation for both execution (`p*_true`) and planning (`p*_est`). Physically, SWAP routing adds two-qubit gates (`n_2q`) and native two-qubit decomposition (`κ_g`), not single-qubit gates (`n_1q`). Keeping planning and execution equations identical prevents structural planning bias when monitor error is zero.
  3. **Expiry semantics (§7.7):** Remove the unjustified `0.5` factor. `_can_finish_before_deadline_if_idle()` evaluates structural compatibility (`n_qubits`, `max_depth`, `classical_ok`), nominal catalogue cost (`nominal_exec_s * spec.price_per_s <= job.budget` at `price_mult = 1.0`, `τ = 1.0`), and idle deadline feasibility (`from_tick + nominal_exec_s / 60 <= deadline_tick`). This expires permanently under-budget jobs immediately without falsely expiring nominally affordable jobs during temporary price shocks.
  4. **External workload model (§8.2):** Model hidden external load on per-slot completion times `_ext_slot_free_at` (`length = spec.slots`), with mean-corrected lognormal duration `mu = log(ext_dur_mean) - 0.5 * 0.4^2` in `traces.py`. Dispatch in `commit()` uses `actual_start = max(start, slot_free_at[s], _ext_slot_free_at[s])` (eliminating double-counting across concurrent and sequential jobs), while `step()` maintains 1-tick-delayed monitor `queue_est_ticks` and `ObservableState.free_slots_frac` never leaks `_ext_slot_free_at`.

- **Consequences:**
  - Logged in `docs/DEVIATIONS.md` (DEV-002 for §5.2 vs §8.2 reconciliation & expiry/external-backlog assumptions) and `docs/THREATS_TO_VALIDITY.md`.
  - Existing `gate-2-green` tag is preserved untouched; changes land in a separate review candidate commit.

- **Verification:** Verified via expanded tests in `tests/test_phase2_simulator.py` covering all five review findings alongside `make gate-0`, `make gate-1`, `make gate-2`, `-m review`, and `make test`.
