# Phase 3 Independent Technical Audit

- **Reviewed Commit:** `00c72b6ffedcf2edc9ff871c9ca5feebff011b91` (`phase-3: implement allocation model, QUBO builder, Ising mapping, and Gate 3 suite`)
- **Reviewed Tag:** `gate-3-green` → `00c72b6ffedcf2edc9ff871c9ca5feebff011b91`
- **Approved Phase 2 Baseline:** `87e9e29ab7405d068c6590d1cb630b9b550f2a1c` (`gate-2-approved`; `gate-2-green` preserved untouched at `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`)
- **Authoritative Specification:** `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` (§§5.1–5.3, 5.6–5.8, 7.4–7.5, 9.1–9.4, 14.1–14.4, 14.6, 20 Gate 3)
- **Audit Mode:** Strict read-only review (zero edits to production code, tests, dependencies, commits, branches, or tags)

---

## 1. Scope and Methodology

This audit inspected all Phase 3 diffs (`87e9e29..00c72b6`), verified repository/tag integrity, reviewed all six Phase 3 production modules line-by-line:
- `src/qrapid/allocation/costs.py` (`146` lines)
- `src/qrapid/allocation/eligibility.py` (`82` lines)
- `src/qrapid/allocation/feasibility.py` (`270` lines)
- `src/qrapid/allocation/model.py` (`168` lines)
- `src/qrapid/quantum/qubo.py` (`457` lines)
- `src/qrapid/quantum/ising.py` (`79` lines)

plus package exports (`allocation/__init__.py`, `quantum/__init__.py`), `tests/test_phase3_allocation_qubo_ising.py` (`1004` lines), `docs/FINDINGS.md`, `docs/THREATS_TO_VALIDITY.md`, `docs/reviews/R1_allocation_qubo_ising.md`, and `docs/reviews/R1_SUPPLEMENTARY_HUMAN_SIGNOFF.md`. Independently constructed edge-case probes and full gate test suites (`gate-0` through `gate-3`, `review`, `make test`) were executed in `.venv/bin/python` against `00c72b6`.

---

## 2. Repository and Baseline Integrity (§A)

- **HEAD & Tags:** Verified `HEAD == gate-3-green^{commit} == 00c72b6ffedcf2edc9ff871c9ca5feebff011b91`; `gate-2-approved^{commit} == 87e9e29ab7405d068c6590d1cb630b9b550f2a1c`; `gate-2-green^{commit} == 6d57a1dc369ba2c57b83a34a658fa83bad9a292d`; working tree clean prior to creating this uncommitted review document.
- **Phase 2 preservation (`git diff --stat 87e9e29..00c72b6`):** Zero modifications to `src/qrapid/envs/`, `src/qrapid/baselines/`, `src/qrapid/core/`, `configs/`, `calibration.json`, or `docs/reviews/R1_qubo_ising.md` (`767fca3`).
- **Phase 4+ isolation:** Confirmed `src/qrapid/solvers/{__init__,cpsat,fallback,heuristics}.py` and `src/qrapid/quantum/{ansatz,decoder,engines,qaoa,resources,sampling,vqe}.py` remain `0` bytes.

---

## 3. Mathematical Audit (§B)

1. **Per-job cost shifting and offset preservation (`qubo.py:286-289`, `175`, `185`):**
   - For each job group $G_i$ (containing eligible options $E_i$ plus `DEFER` when `allow_defer=True`), $s_i = \min_{k \in G_i} \text{raw}[k]$, $\text{cost\_vec}[k] = \text{raw}[k] - s_i \ge 0$, and $\text{cost\_offset} = \sum_i s_i$. For any one-hot state ($\sum_{k \in G_i} x_k = 1\ \forall i$), $\sum_i s_i + \sum_{k \in G_i}(\text{raw}[k] - s_i)x_k = \sum_{i, k \in G_i} \text{raw}[k] x_k$, preserving exact objective differences. Verified exact.
2. **DEFER cost construction and lower bound (`costs.py:57-62`):**
   - Implements $1.0 + 0.5(\text{prio}_i - 1)/2.0 + 0.5 \min(1.0, \max(0.0, (\text{now} - \text{arrival}_i)/\max(1, \text{deadline}_i - \text{arrival}_i)))$. For integer priority $\ge 1$, the lower bound is strictly $\ge 1.0$ (and $\in [1.0, 2.0]$ for priority $\in \{1, 2, 3\}$). Verified exact.
3. **Signed provider-profit handling and SLA-risk accounting (`costs.py:65-92`):**
   - $\hat{P} = \text{clip}(\text{provider\_profit} / \max(10^{-9}, \text{client\_cost}), -1, +1)$ preserves negative margins, increasing `raw_cost` via $-\eta \hat{P} > 0$. `p_viol` is the sole SLA-risk penalty ($\varepsilon \cdot p_{\text{viol}}$); `l_hat` and `q_hat = 1 - est_fidelity` act as continuous preferences without a second `V̂` proxy. Verified exact.
4. **`E_ref` loading, validation, and train-frozen policy (`costs.py:19-54`):**
   - Precedence: non-`None` `defer_inputs["E_ref"]` (or `"e_ref"`) overrides `calibration.json`; omitted/`None` loads `simulator_calibration.E_ref` (default `calibration.json`, calibrated in Phase 2 at `58.504893162803455` synthetic units). `_validate_positive_e_ref` rejects `None`, `bool`, non-numeric, `NaN`/`±inf`, `0.0`, and `< 0.0` via `ContractError`; `58.5049` is never hardcoded. Verified exact. *(See Finding F-5 regarding `raw_cost_matrix` slot lookup fallback.)*
5. **Pairwise capacity exactness (`feasibility.py:58-105`):**
   - `_backend_pairwise_exact` returns `True` iff every subset $U \subseteq I_j$ with $\sum_{i \in U} q_i > Q_j$ contains at least one pair $\{a, b\} \subseteq U$ with $q_a + q_b > Q_j$ (covering single-job overloads $q_i > Q_j$, `(Q_j=5, q=[2,2,2])`, and `Q_j=3, q=[1,1,1,1]`). Matches subset brute-force across 500 random configs. Verified exact for integer positive demands and non-negative integer capacities.
6. **Binary slack representation (`feasibility.py:152-179`, `qubo.py:291-302, 350-353, 50-76`):**
   - $L_j = \lceil \log_2(Q_j + 1) \rceil$ gives $2^{L_j} - 1 \ge Q_j$, spanning $[0, Q_j]$ cleanly (including $Q_j = 0 \implies L_j = 0$); `add_squared_linear` expands $B(\sum_k w_k x_k - Q_j)^2 = B Q_j^2 + \sum_k B(w_k^2 - 2 Q_j w_k)x_k + \sum_{k < l} 2 B w_k w_l x_k x_l$ directly into upper-triangular `Q` and `offset`. Verified exact (`consistent_mask` agrees bit-for-bit across `Q_j ∈ {1..7}` and `G-D`).
7. **One-hot penalty expansion (`qubo.py:322-331`):**
   - $A(1 - \sum_{k \in G} x_k)^2 = A - A \sum_{k \in G} x_k + 2A \sum_{k < l \in G} x_k x_l$ (`x_k^2 = x_k`). Matches independent expansion across 200 instances within `1e-11`. Verified exact.
8. **`c_max`, `A`, `B` edge cases (`qubo.py:309-312`):**
   - `raw_max = max(cost_vec)`, `c_max = 1.0 if raw_max < 1e-6 else raw_max`, `A = kappa_A * c_max`, `B = kappa_B * c_max`, guaranteeing $0 \le \text{cost\_vec}[k] \le c_{\max}$ for all variables including `DEFER` and eliminating zero/near-zero degenerate penalties. Verified exact.
9. **QUBO variable ordering, bit ordering, decoding, and offset (`qubo.py:37-47, 151-176, 265-303`):**
   - Contiguous per-job `x` variables (`options` then `DEFER`), followed by slack variables ordered by local backend index `j` then bit `b`; MSB-first ordering `(b >> (n - 1 - k)) & 1`. *(See Blocking Findings F-1 & F-2 for float truncation in `decode` and `NaN` `global_budget` inconsistency between `feasible_mask` and `check_allocation`.)*
10. **QUBO-to-Ising coefficients, offset, spin convention, and Pauli terms (`ising.py:24-79`):**
    - Under $x_k = (1 - z_k)/2$: $h_k = -a_k/2 - \frac{1}{4}\sum_{l \ne k} b_{kl}$, $J_{kl} = b_{kl}/4$ ($k < l$), $\text{offset}_{\text{Ising}} = c_0 + \frac{1}{2}\sum_k a_k + \frac{1}{4}\sum_{k<l} b_{kl}$, $\text{scale} = \max(10^{-12}, \max(\|h\|_\infty, \|J\|_\infty))$. Matches G-C (`< 1e-12`) and 200 QUBO + 200 random upper-triangular matrices (`< 1e-9`). *(See Finding F-4 for missing validation of lower-triangular `Q` in `qubo_to_ising`.)*

---

## 4. Verification of the Three Implementation Safeguards (§C)

1. **Safeguard 1 (Validate conditional slack-mode theorem assumptions):** `_validate_instance_for_qubo` (`qubo.py:190-237`) enforces integer $Q_j \ge 0$, integer $q_i \ge 1$, finite costs, and finite $\kappa_{A,B} \ge 0$, and explicitly records `penalties["slack_theorem_conditions_met"]` plus `penalties["theorem_violations"]` when any assumption (`allow_defer`, $\kappa_A > 1$, $\kappa_B > 1$, `global_budget is None`) is violated. No claim is made outside these assumptions. *(Note: `global_budget = NaN` passes `_validate_instance_for_qubo` as non-`None`, triggering F-2 in downstream feasibility.)*
2. **Safeguard 2 (Reject invalid pairwise configurations):** `plan_capacity_encoding` (`feasibility.py:140-146`) evaluates `_backend_pairwise_exact` on every binding backend and raises `ContractError` when `capacity_mode="pairwise"` is requested on any inexact configuration. Verified on `G-D`, `(Q_j=5, q=[2,2,2])`, and `500` random configs.
3. **Safeguard 3 (Production vs. independent reference tests in Gate 3):** `tests/test_phase3_allocation_qubo_ising.py` directly executes production `raw_cost_matrix`, `eligible_options`, `build_instance`, `QuboBuilder`, `brute_force_oracle`, `tune_penalties`, and `qubo_to_ising` against independent pure-Python reference loops (`_naive_reference_qubo`, `_subset_pairwise_exact_bruteforce`) and a test-local OR-Tools `cp_model` solver (`_cpsat_reference_solve`), leaving `src/qrapid/solvers/cpsat.py` untouched at `0` bytes.

---

## 5. Independent Test Execution Results (§E)

All six test invocations below were **independently re-executed by this audit** on commit `00c72b6` in `.venv/bin/python` (as distinct from earlier Phase 3 workflow claims):

| Command | Independent Audit Result | Timing |
|---|---|---|
| `make gate-0` | **7 passed**, 42 deselected | `18.32 s` |
| `make gate-1` | **6 passed**, 43 deselected | `1.84 s` |
| `make gate-2` | **20 passed**, 29 deselected | `4.41 s` |
| `make gate-3` | **10 passed**, 39 deselected | `2.89 s` |
| `.venv/bin/python -m pytest -q -m "review"` | **6 passed**, 43 deselected | `1.43 s` |
| `make test` | **49 passed** | `21.53 s` |

---

## 6. Code-Level Findings (with Severity)

### Blocking Findings
- **F-1 [HIGH] — `QuboProblem.decode()` silently truncates non-binary floats and wraps integers (`qubo.py:153-157`):**
  `arr = np.asarray(bits, dtype=np.uint8).reshape(-1)` casts arbitrary numeric inputs to `uint8` *before* checking `(arr == 0) | (arr == 1)`. In direct probe: `qp.decode([0.5, 1.0])` truncated `0.5 -> 0` and returned `Allocation(assign=[-1], feasible=True, objective=1.0)` instead of raising `ContractError` (and `[256, 1]` would wrap to `[0, 1]`). Downstream Phase 5 sampling/decoder logic relies on `decode` failing loudly on non-binary inputs.
- **F-2 [HIGH] — `global_budget = NaN` breaks `feasible_mask()` vs. `check_allocation()` equivalence (`feasibility.py:217, 268-269`, `qubo.py:235`):**
  Neither `_validate_instance_for_qubo` nor `check_allocation` checks `math.isfinite(global_budget)` (or non-bool, `>= 0.0`). In direct probe with `global_budget = float("nan")`: `feasible_mask_bits` (`total_cost <= NaN`) evaluates `False` for all states (`0` feasible states, rejecting even `DEFER`), whereas `check_allocation` (`total_cost > NaN`) evaluates `False` (returning `(True, [])` and marking the job option feasible!). This breaks the core invariant `qp.decode(b).feasible == qp.feasible_mask()[b]`.
- **F-3 [MEDIUM] — Adversarial test coverage gaps in `tests/test_phase3_allocation_qubo_ising.py`:**
  Several adversarial boundaries requested in §D remain untested against production code:
  1. Empty/malformed `AllocationInstance`s (`jobs=[]`, length mismatches, bad `backend_idx`), negative/float capacities/demands, non-finite costs, and negative/`NaN` `kappa_A`/`kappa_B`.
  2. `Q_j = 0` in `QuboBuilder` (0 slack bits on a binding backend).
  3. Non-binary / wrong-length / all-zero / multi-one inputs to `QuboProblem.decode()`.
  4. Forced `capacity_mode="pairwise"` rejection inside `build_instance(...)` and malformed-JSON `calibration.json` error handling.
  5. Explicit mixed-mode (`"none"`, `"pairwise"`, `"slack"`) `var_index` layout test and near-zero `c_max` (`5e-7 → 1.0` vs `1e-6 → 1e-6`) directly on `QuboBuilder`.

### Non-Blocking Findings
- **F-4 [MEDIUM] — `qubo_to_ising()` ignores non-zero lower-triangular entries (`ising.py:27-32`):**
  If a `QuboProblem` has symmetric/non-upper-triangular `Q`, `qubo_to_ising` silently takes `np.triu(Q, k=1)` and ignores `np.tril(Q, k=-1)` (`max|E_ising - E_qubo| = 1.8` in probe). Either raising `ContractError` when `np.any(np.abs(np.tril(Q, k=-1)) > 1e-12)` or validating strict upper-triangular form would prevent silent misuse.
- **F-5 [LOW] — Public `feasibility.py` functions cast capacities/demands to `int64` without integer validation (`feasibility.py:97-98, 123-124, 169, 189-190, 236-237`):**
  Direct calls to `capacity_pairwise_is_exact`, `plan_capacity_encoding`, `qubit_count`, `check_allocation`, and `feasible_mask_bits` use `np.asarray(..., dtype=np.int64)`, silently truncating `[1.9]` to `[1]` if invoked outside `QuboBuilder` (where integer dtype is checked).
- **F-6 [LOW] — Reproducibility documentation gap in `docs/FINDINGS.md` (`lines 52-56`):**
  `docs/FINDINGS.md` accurately describes the `seed=707` (`105/500`, `315/500`, `819`, `195/500`) and `seed=808` (`80/200`, `120/200`) production probe outcomes, which were independently verified consistent with the conditional theorem and Phase 5 landscape risks. However, unlike `R1_allocation_qubo_ising.md` §C.3 (`seed=123`), the exact script defining `global_budget` distribution and trap-counting logic for `seed=707`/`808` was not preserved in `docs/FINDINGS.md` or `scripts/`, reducing one-command reproducibility for those two logged probes.
- **F-7 [LOW] — `raw_cost_matrix` slot fallback and `KeyError` (`costs.py:136-141`):**
  When neither `slots_by_backend` nor `backends` is supplied, `raw_cost_matrix` silently sets `slots = max(1, free_slots_after + 1)`. If `slots_by_backend` is supplied without a backend key, `slots_map[opt.backend_idx]` raises `KeyError` rather than `ContractError`.

---

## 7. Scientific Limitations & Reproducibility Assessment (§D, §F)

- **Empirical findings (`315/500` strict 1-flip traps, `195/500` plateaus, `80/200` `global_budget` failures, `tune_penalties` failing to resolve those `80` cases):** Scientifically sound and consistent with mathematical derivations. Under `κ = 2.0`, even when all six conditional assumptions yield `0/500` global-optimum errors, `63%` of random slack instances still trap 1-flip local descent because slack bits must co-flip with assignment variables. Meanwhile, unencoded `global_budget` (`global_budget_mode="decoder"`) causes `40%` QUBO global-optimum violations in the `seed=808` probe that no penalty multiplier `κ ≤ 16.0` can repair.
- **Reproducibility:** `make gate-0`..`gate-3`, `-m review`, and `make test` are fully deterministic and reproducible. `R1_allocation_qubo_ising.md` §C.3 (`seed=123`) is verbatim reproducible. Recording the `seed=707`/`808` helper script in `docs/FINDINGS.md` or `scripts/` closes the only reproducibility gap.

---

## 8. Required Fixes and Exact Acceptance Criteria Before Phase 4

1. **Fix F-1 (`qubo.py:decode`):** Validate input `bits` shape `(n,)`, forbid `bool` if undesirable or check exact float/int values `np.all((raw == 0) | (raw == 1))` and integer/exact-binary representation *before* casting to `uint8`, raising `ContractError` on `[0.5, 1.0]` or `[256, 0]`.
2. **Fix F-2 (`global_budget` validation):** Validate `global_budget` (`None`, or non-`bool` numeric finite `>= 0.0`) in `_validate_instance_for_qubo` / `build_instance` / `check_allocation` / `feasible_mask_bits`, raising `ContractError` on `NaN`, `±inf`, `bool`, or negative budget so `decode().feasible == feasible_mask()` holds universally.
3. **Fix F-4 & F-5 (recommended contract hardening alongside F-1/F-2):** Assert strict upper-triangular `Q` in `qubo_to_ising` (raising `ContractError` if lower triangle is non-zero), and reject non-integer / float / negative inputs cleanly in public `feasibility.py` functions instead of silent `dtype=np.int64` truncation.
4. **Fix F-3 & F-6 (adversarial tests + probe script log):** Add adversarial tests covering empty/malformed instances, invalid capacities/demands/costs/`kappa`, `Q_j = 0`, `decode` non-binary & non-one-hot cases, `build_instance(..., capacity_mode="pairwise")` rejection, malformed `calibration.json`, mixed-mode `var_index` ordering, and `c_max < 1e-6` on production `QuboBuilder`; record the exact reproducible `seed=707` and `seed=808` probe snippet in `docs/FINDINGS.md`.
5. **Acceptance Criteria for Re-Review:** All existing 49 tests + new adversarial tests pass with zero skips/relaxed assertions (`make gate-0..3`, `-m review`, `make test`), Phase 4+ modules remain `0` bytes, `gate-2-green` and `gate-2-approved` remain untouched, and a dedicated Phase 3 review-fix commit (`phase-3-review`) + tag (preserving `gate-3-green` or updating per owner instruction) is verified clean.

---

## 9. Final Recommendation

**Recommendation: `REVISE`**

**Reasoning:** The core mathematical derivations, objective formulas, conditional slack-mode theorem boundaries, capacity encodings, `E_ref` policy, and V2 §9.3–§9.4 randomized verifications are implemented cleanly and accurately, and all 49 current tests pass upon independent re-execution. However, the audit uncovered two real contract-integrity bugs under edge-case inputs (`decode()` silent `uint8` float/overflow truncation and `global_budget=NaN` breaking `feasible_mask()` vs `check_allocation()` equivalence), silent lower-triangle/float truncation in `qubo_to_ising` and `feasibility.py`, missing adversarial boundary tests in Gate 3, and missing inline reproduction code for the `seed=707`/`808` empirical numbers in `docs/FINDINGS.md`. Fixing these targeted issues before Phase 4 ensures `solvers/` and `quantum/vqe.py` build on hardened contracts.

---

## Supplementary Technical Audit — Verification of Phase 3 Review Fixes (`633cf56`, `86899e4`, `b5c96ad`)

- **Latest Implementation Commit:** `b5c96ad48d7dc38a52d08febc3ac31dc45c5beff` (`phase-3-review: guard raw_cost, defer_cost, kappa, and Q against complex/overflow inputs`)
- **Review-Fix Commit Chain Audited:**
  - `633cf56a2384174c8364e9749265836b34b1155a` (`phase-3-review: harden allocation and QUBO contracts`)
  - `86899e4376e0fc419167a2685f469c14b26b1ae3` (`phase-3-review: reject complex numbers and overflowing integers`)
  - `b5c96ad48d7dc38a52d08febc3ac31dc45c5beff` (`phase-3-review: guard raw_cost, defer_cost, kappa, and Q against complex/overflow inputs`)
- **Preservation Note:** The original §§1–9 audit of `00c72b6` and its historical `Recommendation: REVISE` above remain untouched and reflect the state prior to the `phase-3-review` commits.

### S.1 Re-Review of Findings F-1 Through F-7 Against `b5c96ad`

| Finding | Original Severity | Status at `b5c96ad` | Verification Evidence (`file:line`) |
|---|---|---|---|
| **F-1** | HIGH | **Resolved** | `src/qrapid/quantum/qubo.py:153-169` validates 1D shape `(n,)`, rejects `bool` and unsupported dtypes, checks exact `0`/`1` on integer dtypes and `isfinite` `0.0`/`1.0` on floating dtypes *before* casting to `uint8`. Verified by `test_f1_decode_strict_binary_and_shape_validation` (`tests/test_phase3_allocation_qubo_ising.py:1010-1052`) and `test_complex_and_large_integer_validation`. |
| **F-2** | HIGH | **Resolved** | `src/qrapid/allocation/feasibility.py:19-31` (`validate_global_budget`) accepts only `None` or non-bool, non-complex, finite numbers `>= 0.0`, catching `OverflowError` on huge integers and raising `ContractError`. Applied uniformly in `build_instance` (`model.py:57`), `check_allocation` (`feasibility.py:231`), `feasible_mask_bits` (`feasibility.py:282`), and `_validate_instance_for_qubo` (`qubo.py:232`). Verified by `test_f2_f5_global_budget_and_integer_validation_consistency` (`1055-1155`). |
| **F-3** | MEDIUM | **Resolved** | Added 5 `@pytest.mark.gate3` regression/adversarial test functions in `tests/test_phase3_allocation_qubo_ising.py:1010-1437` covering empty/mismatched `AllocationInstance`s, invalid `capacity`/`demand`/`raw_cost`/`defer_cost`/`kappa`, `Q_j = 0`, forced `"pairwise"` inside `build_instance`, malformed/incomplete calibration JSON, mixed-mode (`none`/`pairwise`/`slack`) `var_index` layout, production `c_max < 1e-6`, and complex/oversized-integer cases. |
| **F-4** | MEDIUM | **Resolved** | `src/qrapid/quantum/ising.py:27-43` (`qubo_to_ising`) validates real integer/floating dtype before `float64` conversion (no silent `ComplexWarning` cast), catches `OverflowError`, asserts finiteness of `Q` and `qp.offset` (`_validate_finite_real`), and raises `ContractError` if `np.any(np.abs(np.tril(Q, k=-1)) > 1e-12)`. Verified by `test_f4_qubo_to_ising_rejects_lower_triangular_and_nonfinite` (`1158-1179`) and `test_complex_and_large_integer_validation` (`1431-1437`). |
| **F-5** | LOW | **Resolved** | `src/qrapid/allocation/feasibility.py:34-52, 186-193` (`validate_int_array`, `slack_bit_count`) rejects bool, complex, float/fractional, `< min_value`, and `uint64 > int64.max` overflow across `capacity_pairwise_is_exact`, `plan_capacity_encoding`, `qubit_count`, `check_allocation`, and `feasible_mask_bits`. Verified by `test_f2_f5_global_budget_and_integer_validation_consistency` (`1129-1155`). |
| **F-6** | LOW | **Resolved** | Committed standalone deterministic reproduction script `scripts/probe_phase3_slack_traps.py` (`seed=707`, `seed=808`) and linked its command `.venv/bin/python scripts/probe_phase3_slack_traps.py` in `docs/FINDINGS.md:53-57`. Re-executed at `b5c96ad` with identical outputs. |
| **F-7** | LOW | **Resolved** | `src/qrapid/allocation/costs.py:78-79, 98-100, 144-169` (`option_raw_cost`, `raw_cost_matrix`) raises `ContractError` on missing keys, out-of-range backend indices, invalid `slots` (`bool`, non-int, `< 1`), invalid container types, and non-finite computed costs. Verified by `test_f3_f7_adversarial_malformed_instances_boundaries_and_costs` (`1182-1203`). *(Retains explicit `max(1, free_slots_after + 1)` fallback only when both `slots_by_backend` and `backends` are omitted.)* |

### S.2 Complex-Number and Oversized-Integer Validation Coverage (`b5c96ad`)
`test_complex_and_large_integer_validation` (`tests/test_phase3_allocation_qubo_ising.py:1338-1437`) verifies that `ContractError` (never `TypeError`, `OverflowError`, or silent truncation) is raised across:
- `QuboProblem.decode()`: `[1+0j, 0+0j]`, `np.array([1+0j, 0j], complex128)`, `[2**53+1, 0]`, `[2**60, 0]`, `[2**100, 0]`, `[float(2**53), 0.0]`, `[257, 0]`.
- `E_ref` (`raw_cost_matrix`) & `global_budget` (`QuboBuilder.build`, `check_allocation`, `feasible_mask_bits`, `build_instance`): `1+2j`, `58.5+0j`, `np.complex128(58.5+0j)`, `10**400`, `2**1024`.
- `capacity` & `demand` (`capacity_pairwise_is_exact`, `plan_capacity_encoding`, `qubit_count`, `check_allocation`, `feasible_mask_bits`, `QuboBuilder.build`): `np.complex128([1+0j])`, `np.array([2**100], object)`, `np.array([2**63+1], uint64)`.
- `raw_cost`, `defer_cost`, `PenaltyConfig.model_construct(kappa_A=...)` (`_validate_instance_for_qubo`), and `qubo_to_ising()`: `1+2j`, `np.complex128(2+0j)`, `10**400`, `2**1024`.

### S.3 Local Execution Results at `b5c96ad`
*(Identified explicitly as local execution results in `.venv/bin/python`, not external CI runs.)*
- `make gate-0`: **7 passed**, 47 deselected (`17.98 s`)
- `make gate-1`: **6 passed**, 48 deselected (`1.84 s`)
- `make gate-2`: **20 passed**, 34 deselected (`4.38 s`)
- `make gate-3`: **15 passed**, 39 deselected (`3.12 s`)
- `.venv/bin/python -m pytest -q -m "review"`: **6 passed**, 48 deselected (`1.43 s`)
- `make test`: **54 passed** (`21.53 s`)
- `.venv/bin/python scripts/probe_phase3_slack_traps.py`: exited `0`, reproducing `kap=1.0: fail_global=105/500`, `kap ∈ {1.5, 2.0, 4.0, 8.0}: fail_global=0/500`, `kap=2.0: strict_trap_insts=315 plateau_insts=195 total_strict_traps=819`, and `global_budget slack: checked=200 fail_at_k2=80 tuned_recovered=120`.

### S.4 Repository Integrity, Tag Verification, and Phase 4+ Isolation
- **Ancestry & Sync:** `main` and `origin/main` align at `b5c96ad48d7dc38a52d08febc3ac31dc45c5beff` (on top of `86899e4` → `633cf56` → `00c72b6` → `7b5baca` → `87e9e29`).
- **Tag targets (local vs. `origin`):**
  - `gate-2-green` → local commit `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`; remote `origin` `refs/tags/gate-2-green` = `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`.
  - `gate-2-approved` → local annotated tag `5cc6c24ceff523c63cf30d085865081ee217f4c8` targeting commit `87e9e29ab7405d068c6590d1cb630b9b550f2a1c` (local-only; not pushed to `origin`).
  - `gate-3-green` → local annotated tag `92bc3567a665090e818bf81fb6a026486fe4c69c` targeting commit `00c72b6ffedcf2edc9ff871c9ca5feebff011b91` (local-only; preserved untouched, not moved or overwritten).
  - No Gate 3 approval tag has been created.
- **Phase 4+ modules (`src/qrapid/solvers/*` and `src/qrapid/quantum/{ansatz,decoder,engines,qaoa,resources,sampling,vqe}.py`):** Verified `0` bytes each.

### S.5 Supplementary Recommendation
- **Recommendation (on `b5c96ad`):** **`PROCEED`** (ready for human Gate 3 approval; all blocking findings F-1..F-3 and non-blocking hardenings F-4..F-7 have been resolved, verified locally, and tested without weakening any assertions).

