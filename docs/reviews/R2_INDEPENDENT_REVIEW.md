# Independent Technical Audit Report — Phase 5 R2 Design Review

- **Target Document Reviewed:** `docs/reviews/R2_quantum_vqe.md` (Draft 1 -> Draft 2 -> Draft 3 -> Targeted Draft 4 -> Draft 5 -> Routing Revision Draft 6)
- **Authoritative Specification:** `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` (§§5.8–5.9, §6.4, §8.3, §9.2–9.4, §10.3, §14.6–14.8, §16.2, §17.4, §18, §19.1–19.2, §20 Gate 5)
- **Verified Baseline Commit:**
  - `HEAD == origin/main`: `db6eca93927c80693d957e92ff637a42b4ab4282` (`docs: record human Gate 4 approval for 6464adf`)
  - Approved Phase 4 implementation (`gate-4-green`): tag object `e11d6a94f4fc1a72ee6499f7d24e5170f1a7e687` -> commit `6464adf963989ddd719503a3ef77adcf21369be4`
  - Preserved immutable tags: `gate-0-green`, `gate-1-green`, `gate-2-green`, `gate-2-approved`, `gate-3-green`, `gate-4-green`
- **Audit Mode:** Strictly read-only design review (zero Phase 5 implementation code, zero stub edits, zero dependency changes, zero commits/tags created).
  - Historical Rounds 1–3 reviewer: `research` subagent `26598c89-e118-47e6-8650-7e6077cbc509`
  - Fresh Draft 4–5 reviewer: `research` subagent `a3284778-42de-4798-8872-32e38d654f78`
  - Fresh Draft 6 (Policy A Routing) reviewer: `research` subagent `daa72a47-086f-40a3-aa80-a111b12a9140`
- **Date:** 2026-12-16
- **Review Progression:**
  - **Round 1 (Draft 1):** **`REVISE`** (2 `HIGH`: `H-1`, `H-2`; 3 `MEDIUM`: `M-1`, `M-2`, `M-3`; 2 `LOW`: `L-1`, `L-2`)
  - **Round 2 (Draft 2):** **`REVISE`** (all 7 Round-1 findings resolved; 1 `MEDIUM`: `N-1`; 1 `LOW`: `N-2`)
  - **Round 3 (Draft 3):** **`PROCEED`** (`N-1` & `N-2` resolved; `0` remaining findings)
  - **Fresh Audit Round 4 (Draft 4 — Targeted Pre-Approval Revision):** **`REVISE`** (1 `MEDIUM`: `M-1` row-major `grid` contiguous row-boundary routing; 1 `LOW`: `L-1`)
  - **Fresh Audit Round 5 (Draft 5):** **`PROCEED`** (`M-1` & `L-1` verified resolved; `0` remaining findings)
  - **Fresh Audit Round 6 (Draft 6 — Policy A Routing Semantics):** **`PROCEED`** (`0` `BLOCKING`, `0` `HIGH`, `0` `MEDIUM`, `2` non-blocking `LOW` implementation notes: `D6-L1`, `D6-L2`)
- **Final Independent Recommendation:** **`PROCEED`** *(Draft 6 of `docs/reviews/R2_quantum_vqe.md` is verified mathematically and architecturally sound under Policy A dynamic mapping; awaiting explicit human `PROCEED` sign-off on `D1`–`D5` and `Decision` before Phase 5 coding begins).*

---

## 1. Scope and Audit Methodology

1. Audited Draft 6 of `docs/reviews/R2_quantum_vqe.md` against `Q_RAPID_IMPLEMENTATION_PLAN_V2.md`, existing Phase 1–4 production modules (`core/constants.py`, `core/errors.py`, `core/config.py`, `quantum/qubo.py`, `quantum/ising.py`, `allocation/feasibility.py`, `envs/noise.py`, `solvers/fallback.py`, `metrics/collectors.py`), and `calibration.json` / `configs/*.yaml`.
2. Executed independent numerical, statevector, and graph-routing verification scripts in `.venv/bin/python` (CPU-only Python 3.12, read-only, zero workspace modifications).
3. Audited Policy A routing equations, all 8 new Gate 5 routing/equivalence test requirements (§10 #12), Level-1 noise consistency (§10 #13), oracle isolation (§6.1), zero-byte Phase 5–12 stub integrity, and MacBook Air M2 resource/runtime feasibility.

---

## 2. Independent Mathematical, Routing & Resource Verifications

1. **QUBO-to-Ising Mapping (`G-C` Check):**
   - Verified $x_k = (1 - Z_k)/2$ produces $h_k = -Q_{kk}/2 - \frac{1}{4}\sum_{l \ne k} b_{kl}$, $J_{kl} = b_{kl}/4$, $\text{offset}_{\text{Ising}} = c_0 + \frac{1}{2}\sum_k Q_{kk} + \frac{1}{4}\sum_{k<l} b_{kl}$.
   - Golden Vector `G-C` (`Q = [[1, 2], [0, -1]]`, `offset = 0.5`): `h = (-1.0, 0.0)`, `J_01 = 0.5`, `offset_Ising = 1.0`, energies `[0.5, -0.5, 1.5, 2.5]`, `max_diff = 0.0`.
2. **Statevector Gate Action & Engine Parity:**
   - Verified MSB-first `RX/RY/RZ/CNOT/CZ` conventions against PennyLane `default.qubit` (`n=4`: `max_abs_diff = 1.3877787807814457e-16`, `norm_err = 0.0`).
   - Confirmed `pennylane-lightning==0.45.0` raises `QuantumFunctionError` with `diff_method="backprop"`; `PennyLaneEngine.value_and_grad` and `adam` must enforce `device == "default.qubit"`, `mode == "ideal"`, `noise_level == 0`.
3. **Initial-State Preparation Circuits (`Draft 4/5`):**
   - `zero`: empty prep `()` -> `(init_n_1q=0, init_ideal_n_2q=0, init_routing_swaps=0, init_n_2q=0, init_depth=0)`.
   - `hadamard` (`|+>^n`, VQE `hadamard` & QAOA `mixer="x"`): `[H(0), ..., H(n-1)]` -> `(init_n_1q=n, init_ideal_n_2q=0, init_routing_swaps=0, init_n_2q=0, init_depth=1)`.
   - `onehot_w` (`|ψ_W>`, VQE `onehot_w` & QAOA `mixer="xy"`): `{RY, CNOT}` prep circuit (`onehot_prep_ops`): `init_n_1q = sum_{m=1} 1 + sum_{m>=2} 2(m-1)`, `init_ideal_n_2q = sum_{m>=2} (2m-3)`. Verified `max_diff <= 1.665e-16` across `m=1..8` and multi-group + slack cases, plus 2-CNOT `|W_3>` fidelity ceiling `0.87268` (`ADR-0004` + `DEVIATIONS.md`).
4. **Policy A Dynamic Logical-to-Physical Routing (`Draft 6` — verified by `daa72a47-086f-40a3-aa80-a111b12a9140`):**
   - **Permutation & shortest paths:** Bidirectional `pi[logical] -> physical` and `inv_pi[physical] -> logical` initialized to `[0..n-1]`, propagated continuously from `prep_ops` through `body_ops` with zero end-of-circuit restoration. On `G_dev = ({0..n-1}, device_edges(device.topology, n))` (`d = 1` on `all_to_all`), queue BFS with ascending-sorted adjacency lists (`sorted(adj[node])`) was proved and exhaustively verified across `line`, `ring`, `grid`, and `heavy_hex_like` (`n = 2..14`) to select the unique **lexicographically smallest** shortest path `(w_0 = p_u, ..., w_d = p_v)`.
   - **SWAP update & physical count equations:** Each routed 2Q gate/block inserts `d(pi_{t-1}[u_t], pi_{t-1}[v_t]) - 1` adjacent physical SWAPs (`SWAP(a,b) = CNOT(a,b)·CNOT(b,a)·CNOT(a,b)` = `3` physical CNOTs, `0` 1Q, `0` phase), updating `pi`/`inv_pi` immediately after every SWAP. Exact physical counts are `routing_swaps = init_routing_swaps + body_routing_swaps`, `n_2q = ideal_n_2q + 3 * routing_swaps`, and `depth = ASAP(routed_prep_ops + routed_body_ops)`.
   - **Unitary equivalence & V2 reconciliation:** Output measurement maps physical wire `pi_final[q]` to logical variable `q` (`b_log[q] = b_phys[pi_final[q]]`), giving $P_{\pi_{\text{final}}^{-1}} U_{\text{phys}} |\psi_{\text{init}}\rangle = U_{\text{log}} |\psi_{\text{init}}\rangle$ (`max_err = 0.000e+00` across random complex states and 25-gate random circuits on all 5 topologies at `n ∈ {4, 6, 8}`). Reconciles V2 §14.7 `line 1300`'s stale static sum (`[(0,2),(1,2)]` static `1` vs Policy A `2`; `[(0,2),(0,1),(0,2)]` Policy A `1` vs stale static `2` vs Policy B `4`).
   - **Independent trace checks (`max_sv_diff = 0.000e+00`):**
     - `3-qubit xy` clique on `line` (`p=1`): `n_1q = 28`, `ideal_n_2q = 15`, `routing_swaps = 3`, `n_2q = 24`, `pi_final = [0, 2, 1]`.
     - `E_J = [(0,1),(0,2)]` on `line` (`p=1` & `p=2`): `p=1 -> (n_1q=11, swaps=1, n_2q=7, pi=[1,0,2])`; `p=2 -> (n_1q=19, swaps=1, n_2q=11, pi=[1,0,2])` (`4p + 3`).
     - `[(0,2),(0,1),(0,2)]` on `line`: Policy A `1` SWAP (`pi=[1,0,2]`) vs Policy B `4` SWAPs.
     - `grid n=6 CNOT(2,3)`: `2` SWAPs, `pi_final = [1, 2, 0, 3, 4, 5]`.
     - `grid n=4 onehot_w G0=(0,1,2), S=(3,)`: `init_routing_swaps = 1`, `init_n_2q = 6`, `pi_final = [1, 0, 2, 3]`.
     - Consecutive shared qubits: `[(0,2),(1,2)]` (`n=3 line`, `2` SWAPs) and `[(0,3),(0,2)]` (`n=4 line`, `2` SWAPs, `pi_final = [2, 0, 1, 3]`).
5. **Level-1 Noise Consistency & Resource Projections:**
   - Verified `NoisyEngineWrapper` and `run_qaoa` pass exact Policy A physical counts `(n_1q, n_2q)` to `apply_level1_noise` with zero double-counting, `0.0` diff at `p=0`, and strict monotonic decay as prep, body, or routing SWAPs grow.
   - Verified Track-A arithmetic (`smoke`: `45–135 s`; `standard`: `45–135 min` single-worker / `11.25–33.75 min` ideal 4-worker, explicitly labelled as unmeasured extrapolations distinct from `calibration.json`).

---

## 3. Complete Chronological Audit Findings (`Rounds 1–6`)

### Rounds 1–5 Summary
- **Rounds 1–3 (`26598c89-e118-47e6-8650-7e6077cbc509`):** Resolved `H-1, H-2, M-1, M-2, M-3, L-1, L-2, N-1, N-2`; Round 3 issued `PROCEED`.
- **Rounds 4–5 (`a3284778-42de-4798-8872-32e38d654f78`):** Resolved `M-1` (row-major `grid` contiguous row-boundary routing) and `L-1` (explicit dict key enumeration & `NoisyEngineWrapper` `qp=None` routed body delegation); Round 5 issued `PROCEED`.

### Fresh Audit Round 6 (`daa72a47-086f-40a3-aa80-a111b12a9140` — Draft 6)

| ID | Severity | Location | Finding / Implementation Note | Blocking? |
|---|---|---|---|---|
| **D6-L1** | LOW | `R2_quantum_vqe.md:184` | Prose mentions *"adding `ansatz_*` from `circuit_counts` body keys + explicit `init_*`"* when `qp is None` and `spec.init == "onehot_w"`. Since `circuit_counts(spec, None, ...)` raises `ContractError` for `onehot_w` without `qp`, Phase 5 should compute body `ansatz_*` counts via `circuit_counts(AnsatzSpec(spec.n_qubits, "zero", spec.ops), None, device=device)` (or `route_sequence(spec.ops, device)`) before adding explicit `(init_n_1q, init_n_2q)`. | No (non-blocking implementation note) |
| **D6-L2** | LOW | `R2_quantum_vqe.md:146, 164` | Prose refers to `compile_and_route` (line 146) and `route_and_run` (line 164), whereas §§1, 3C, 3E.3 (lines 22, 110, 161) name the `resources.py` router helper `route_sequence`. Phase 5 should standardize on `route_sequence`. | No (non-blocking naming cleanup) |

- **Remaining Findings in Draft 6:** `BLOCKING: 0`, `HIGH: 0`, `MEDIUM: 0`, `LOW: 2` (non-blocking notes `D6-L1`, `D6-L2`).

---

## 4. Oracle Leakage, Stub Isolation & Governance Verification

- **Oracle Boundary (§6.1):** Exact statevector probabilities and `brute_force` optima never enter online ranking, `solve_round` decisions, or controller/RL observations.
- **Phase 5–12 Stub Isolation:** Verified all Phase 5–12 empty stubs (`0` bytes) across `src/`, `experiments/`, and `dashboard/` remain untouched (`git diff --stat` empty; `HEAD == origin/main == db6eca93927c80693d957e92ff637a42b4ab4282`).
- **Decisions Preserved (`D1`–`D5`):** Dedicated `QAOAResult` (`D1`), validated `init_state` + `default.qubit`-only `adam` + complete prep metadata (`D2`), synthetic `degree <= 3` `heavy_hex_like` (`D3`), validation + Policy A routing & `{H}`/`{RY, CNOT}` init accounting + `"CRY"` rejection + `1e-12` epsilon (`D4`), static Track-A `instance_factory.py` only (`D5`).

---

## 5. Final Independent Recommendation

- **Disposition:** **`PROCEED`** *(Draft 6 of `docs/reviews/R2_quantum_vqe.md` passes fresh independent audit with **zero BLOCKING, HIGH, or MEDIUM findings** (`2` non-blocking LOW implementation notes `D6-L1` and `D6-L2` recorded above) and is ready for explicit human `PROCEED` sign-off on `D1`–`D5` before Phase 5 implementation begins.)*
