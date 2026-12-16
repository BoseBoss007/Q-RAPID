# AGENTS.md — Q-RAPID (read `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` for details)

1. Work strictly in phase order (0 → 12). Do not start phase N+1 until `make gate-N` is green AND any design review required before it is signed off by a human (`Decision: PROCEED` in `docs/reviews/R#_*.md`).
2. Before coding R1–R7 topics, write the review file, then STOP and ask for sign-off. Do not self-approve.
3. Contracts (class names, signatures, shapes, constants) are binding. Any change requires an ADR (`docs/adr/`) and an entry in `docs/CONTRACT_CHANGES.md` in the same commit. Any departure from the plan requires an entry in `docs/DEVIATIONS.md`.
4. Hard limits: Python 3.12, CPU-only torch, ≤ 14 qubits (`QUBIT_CAP_HARD`), ≤ 12 for training loops, MSB-first bit order, x = (1 − Z)/2, float64 physics.
5. Information rules: agents see only `ObservableState` and shot-estimated quantities. Oracle, exact statevector quantities and surrogate outputs MUST NOT reach any agent input. Surrogate-mode rows MUST NOT appear in reported results.
6. Determinism: seeded generators only; no global RNG; every run writes config snapshot + manifest; training is resumable.
7. Honesty: never fabricate, hard-code or tune-to-pass results. Record unexpected measurements in `docs/FINDINGS.md`. Never edit a test to hide a failure — fix the code or file an ADR.
8. Dependency pins are CANDIDATES until Phase 0 passes on this Mac (see plan §12). Do not install packages outside the lock without an ADR.
9. Do not implement extensions E1–E3 before milestone M2 (Phase 10 complete).
10. Commit after each green gate (`phase-N: …`, tag `gate-N-green`). If blocked after 3 attempts, write `docs/BLOCKERS.md` and stop.
