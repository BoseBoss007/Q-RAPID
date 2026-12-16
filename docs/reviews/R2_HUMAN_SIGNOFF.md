# R2 Design Review Human Sign-off — Phase 5 Authorization

- **Project:** Q-RAPID / RAQO
- **Date:** 2026-12-16
- **Approved by:** Project owner
- **Decision:** `PROCEED`
- **Authorized Scope:** Phase 5 only (Quantum Simulation, Policy A Dynamic Routing, Resource Accounting, VQE, QAOA, Sampling, Decoding, `solve_round` Quantum Route, Static Track-A `instance_factory.py` & Benchmark Harness). Phases 6–12 remain **unauthorized** and untouched at `0` bytes.
- **Design & Audit Records:**
  - Design Specification: `docs/reviews/R2_quantum_vqe.md` (Draft 6, `Decision: PROCEED`)
  - Independent Audit Report: `docs/reviews/R2_INDEPENDENT_REVIEW.md` (`PROCEED`; Rounds 1–6, `0` BLOCKING/HIGH/MEDIUM findings, `2` non-blocking LOW notes `D6-L1`/`D6-L2`)
  - Decision Record & Contracts: `docs/adr/ADR-0004-phase5-quantum-engines-vqe-qaoa.md`, `docs/CONTRACT_CHANGES.md`, `docs/DEVIATIONS.md`
- **Approved Design Decisions:**
  - `D1`: Dedicated `QAOAResult` structural peer sharing the 13 non-`spec` fields of `VQEResult` + `(p, mixer, device, spec: AnsatzSpec | None = None)`.
  - `D2`: Validated optional `init_state` in `PennyLaneEngine.value_and_grad`; `adam`/backprop restricted to `default.qubit`, `mode="ideal"`, `noise_level == 0`; complete preparation metadata passed to `NoisyEngineWrapper` / `apply_level1_noise`.
  - `D3`: Deterministic synthetic `degree <= 3` `heavy_hex_like` topology in `device_edges`; Phase 2 `envs/noise.py` unchanged.
  - `D4`: Strict input validation, `qp`/`job_groups` requirement for `xy` accounting, `"CRY"` execution rejection until Phase 11 E1, `(E - e_lb)/(max(0.0, e_ub - e_lb) + 1e-12)` degeneracy safeguard, Policy A dynamic routing, and exact `{H}` / `{RY, CNOT}` preparation circuits & gate counts.
  - `D5`: Static Track-A `envs/instance_factory.py` only in Phase 5; Phase 6 RL environments untouched.
  - **Authoritative Routing Policy:** Policy A (Dynamic Logical-to-Physical Mapping via single shared `route_sequence` helper maintaining continuous `pi`/`inv_pi`, `3` physical CNOTs/SWAP, physical gate counts/depth passed without double-counting to Level-1 noise, output decoding via `pi_final`, and resolution of `D6-L1` & `D6-L2`).
- **Preserved Carry-Forward Items (`PHASE4_HUMAN_SIGNOFF.md`):**
  - `R-1` (isolated aggregate `trace_set_hash`), `R-2` (infinite `cohens_dz` guard in Phase 10 strict JSON exporters), `R-3` (`run_classical_s1_episode` per-tick YAML parse).
