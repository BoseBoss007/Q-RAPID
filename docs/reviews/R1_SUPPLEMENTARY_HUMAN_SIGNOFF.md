# Supplementary R1 Human Sign-off — Allocation Model, QUBO, and Ising

- **Project:** Q-RAPID
- **Date:** 2026-12-16
- **Approved by:** Project owner (`PROCEED` issued after final mathematical and documentation audit)
- **Reviewed document:** `docs/reviews/R1_allocation_qubo_ising.md` (supplement to `docs/reviews/R1_qubo_ising.md`, whose prior approval at `767fca3` is preserved unchanged)
- **Approved Phase 2 Baseline Commit:** `87e9e29ab7405d068c6590d1cb630b9b550f2a1c`
- **Immutable Baseline Tags:**
  - `gate-2-green` → `6d57a1dc369ba2c57b83a34a658fa83bad9a292d` (preserved untouched)
  - `gate-2-approved` → `87e9e29ab7405d068c6590d1cb630b9b550f2a1c` (created before Phase 3 coding)

## Binding Implementation Safeguards

Phase 3 implementation proceeds subject to three mandatory safeguards specified in human approval:

1. **Conditional slack-mode theorem boundaries:** Validate all six theorem assumptions explicitly (`allow_defer`, shifted `0 <= cost_vec <= c_max` on finite inputs, integer `Q_j >= 0` & `q_i >= 1`, exact capacity encoding / `L_j = ceil(log2(Q_j + 1))`, `kappa_A, kappa_B > 1`, no binding unencoded `global_budget`) and never claim feasible-optimum preservation outside those stated conditions.
2. **Pairwise capacity validation:** Explicitly validate `capacity_pairwise_is_exact` on every instance; automatically or explicitly use exact slack encoding whenever pairwise is not exact, and **reject** (raise `ContractError`) any forced `capacity_mode="pairwise"` configuration on a binding backend where pairwise exactness fails.
3. **Production vs. independent reference verification in Gate 3:** Gate 3 must test the actual Phase 3 production implementations (`src/qrapid/allocation/*`, `src/qrapid/quantum/{qubo,ising}.py`) directly against independent reference calculations (`>= 200` / `>= 500` randomized sweeps, `G-A`..`G-D`, CP-SAT comparisons, Ising sign/bit-order negative controls, and 1,000-queue window checks).

## Decision

- Supplementary R1 is **approved (`PROCEED`)** for Phase 3 implementation only.
- Phase 3 must stop at Gate 3 for independent review and human approval before Phase 4 begins.
