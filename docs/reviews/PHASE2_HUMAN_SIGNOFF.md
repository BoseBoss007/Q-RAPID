# Phase 2 Human Sign-off

- **Project:** Q-RAPID
- **Date:** 2026-12-16
- **Approved by:** Project owner (explicit approval in ChatGPT conversation)
- **Reviewed candidate:** `d538882fd88d4f5260072072fb068427e9075d06`
- **Local verification reported by project owner:**
  - `.venv/bin/python -m pytest -q -m "review"`: 6 passed, 33 deselected
  - `make gate-0`: 7 passed, 32 deselected
  - `make gate-1`: 6 passed, 33 deselected
  - `make gate-2`: 20 passed, 19 deselected
  - `make test`: 39 passed

## Approved modelling decisions

The project owner explicitly approved all five Phase 2 review decisions:

1. **DEV-001 defaults:** retain configurable `refund_fraction = 0.5` and `energy_price = 0.10` as experimental defaults; preserve sensitivity analysis in the evaluation.
2. **Fidelity convention:** adopt the V2 §8.2 fidelity equation as normative for planning and execution, and document the discrepancy with §5.2.
3. **Reference circuit:** use 6 qubits, depth 100, and `f2q = 0.35` as the reference configuration.
4. **Expiry semantics:** use nominal catalogue cost for permanent unaffordability checks, avoiding expiry caused solely by temporary price multipliers.
5. **External workload:** accept the per-slot external workload model and its documented chunking approximation as a simulation limitation.

## Gate decision

Phase 2 human review is **approved** against the reviewed candidate and the reported local test results. The existing `gate-2-green` tag must remain untouched because it identifies the earlier baseline. A new Gate 2 baseline/tag should identify the approved candidate or the subsequent sign-off commit, with the exact target SHA recorded. Phase 3 may begin only from the approved baseline and must retain the V2 phase gates and design-review checkpoints.

This sign-off records approval of the stated modelling assumptions and review candidate; it does not claim independent reproduction of the user's local test run by GitHub CI.
