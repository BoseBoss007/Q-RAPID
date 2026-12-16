# Design Review R1 — Allocation Model, QUBO Builder, and Ising Mapping

- **Status:** Human sign-off recorded (Revised per review feedback; Phase 0 & Phase 1 complete)
- **Plan References:** §5.1–§5.3, §5.6–§5.9, §9.1–§9.4, §14.1, §14.3–§14.4, §14.6, §20 (Gate 3)

---

## 1. Scope

Modules covered by Phase 3 (to be implemented only after Phase 2 is green and this review is signed off with `Decision: PROCEED`):

- `src/qrapid/allocation/eligibility.py` — `eligible_options`, hard checks (§7.4), uncertainty-aware chance constraints (§5.2), `MAX_ELIGIBLE_PER_JOB = 3` pruning.
- `src/qrapid/allocation/costs.py` — `raw_cost_matrix` (§5.3), signed provider margin `P̂`, single SLA-risk term `p_viol`, quality preference `Q̂`, `defer_cost`.
- `src/qrapid/allocation/feasibility.py` — `capacity_pairwise_is_exact`, `plan_capacity_encoding`, `qubit_count`, `check_allocation`, `feasible_mask_bits`.
- `src/qrapid/allocation/model.py` — `build_instance` (window planning with slack-aware `qubit_count` recomputation).
- `src/qrapid/quantum/qubo.py` — `VarRef`, `QuboProblem`, `QuboBuilder`, `bits_matrix`, `add_squared_linear`, `tune_penalties` (offline-only), `brute_force_oracle` (evaluation-only).
- `src/qrapid/quantum/ising.py` — `IsingProblem`, `qubo_to_ising`, `ising_energies`, `pauli_terms`.
- `tests/golden/` (golden vectors G-A through G-D, `c_max` edge cases, and pairwise counterexamples) and `tests/test_phase3_allocation_qubo_ising.py`.

*(Per §21.3, Phase 2 — simulator, noise, traces, splits, and baseline schedulers — executes before Phase 3; Phase 3 starts only after `make gate-2` is green AND this review carries `Decision: PROCEED`.)*

---

## 2. Mathematical Correctness (Independent Re-Derivations)

### 2.1 Bit Ordering and Spin Convention (§14.1)

- **MSB-first ordering:** For `n` binary variables `x_0, ..., x_{n-1}`, basis-state index `b ∈ {0, ..., 2^n - 1}` encodes `x_k = (b >> (n - 1 - k)) & 1`. Variable `0` is the most significant bit (matching PennyLane's `qml.probs(wires=range(n))`).
- **Spin map:** `x_k = (1 - z_k) / 2 ⇔ z_k = 1 - 2 x_k`. Thus `x_k = 0 ↔ z_k = +1` and `x_k = 1 ↔ z_k = -1`.
- **Demonstration (`n = 2`):**
  - `b = 0 → x = (0, 0), z = (+1, +1)`
  - `b = 1 → x = (0, 1), z = (+1, -1)`
  - `b = 2 → x = (1, 0), z = (-1, +1)`
  - `b = 3 → x = (1, 1), z = (-1, -1)`

### 2.2 Per-Job Cost Shift (§9.1)

For each job group `G_i`, define `s_i = min_{k ∈ G_i} raw_cost[k]`, `cost_vec[k] = raw_cost[k] - s_i ≥ 0`, and `cost_offset = Σ_i s_i`. For any one-hot assignment (`Σ_{k ∈ G_i} x_k = 1` for every `i`):
```text
Σ_k cost_vec[k] x_k + cost_offset
  = Σ_i Σ_{k ∈ G_i} (raw_cost[k] - s_i) x_k + Σ_i s_i
  = Σ_i (Σ_{k ∈ G_i} raw_cost[k] x_k - s_i · 1 + s_i)
  = Σ_i Σ_{k ∈ G_i} raw_cost[k] x_k
```
Thus per-job shifting guarantees `cost_vec ≥ 0` (required by the penalty Lemma) while preserving exact objective differences across all feasible assignments.

### 2.3 QUBO Expansion (§5.6, §9.1)

For binary variables `x_k ∈ {0, 1}` (`x_k^2 = x_k`), `E(x) = xᵀ Q x + offset` with upper-triangular `Q` (diagonal holds linear terms):

1. **Economic term:** `Q[k, k] += cost_vec[k]`.
2. **One-hot assignment penalty:**
   ```text
   A (1 - Σ_{k ∈ G} x_k)^2
     = A (1 - 2 Σ_{k ∈ G} x_k + Σ_{k ∈ G} x_k^2 + 2 Σ_{k < l ∈ G} x_k x_l)
     = A + Σ_{k ∈ G} (-A) x_k + Σ_{k < l ∈ G} (2A) x_k x_l
   ```
   Updates: `Q[k, k] += -A`, `Q[k, l] += 2A` (`k < l`), `offset += A`.
3. **Pairwise capacity penalty** (used when `capacity_pairwise_is_exact` is `True`): for local backend `j` and `i < i'` with `q_i + q_i' > Q_j`: `Q[k_{ij}, k_{i'j}] += B`.
4. **Binary slack capacity penalty** (`add_squared_linear`, used when pairwise is not exact): with slack bits `L_j = ceil(log2(Q_j + 1))` and weights `w_{jb} = 2^b` (`b = 0, ..., L_j - 1`),
   ```text
   B (Σ_k w_k x_k - T)^2
     = B T^2 + Σ_k B (w_k^2 - 2 T w_k) x_k + Σ_{k < l} (2 B w_k w_l) x_k x_l,  T = Q_j.
   ```
   Since `Σ_{b=0}^{L_j - 1} 2^b s_{jb}` represents every integer in `[0, 2^{L_j} - 1] ⊇ [0, Q_j]`, for any used capacity `u ∈ [0, Q_j]` there exists a unique slack bitstring `s = Q_j - u` yielding zero penalty; any `u > Q_j` gives `u + s - Q_j ≥ 1`, incurring penalty `≥ B`.

### 2.4 `c_max` Definition, Penalty Rule, and Pairwise Capacity Exactness (§5.6, §9.1, §14.3)

**Exact `c_max` rule (single source of truth, §9.1):**
```text
raw_max = max_k cost_vec[k]   (0.0 if empty)
c_max   = 1.0 if raw_max < 1e-6 else raw_max
A       = kappa_A * c_max     (default kappa_A = 2.0)
B       = kappa_B * c_max     (default kappa_B = 2.0)
```
*Note on V2 §5.6 vs §9.1:* §5.6 writes `c_max = max_k cost_k` in the abstract formula, while §9.1 specifies `if c_max < 1e-6 then c_max = 1.0` (`c_max >= 1e-6 enforced`). Using the §9.1 rule ensures that both **all-zero** shifted costs (`max_k cost_vec[k] = 0.0`, e.g., uniform costs across all options and DEFER) and **near-zero** shifted costs (`0 < max_k cost_vec[k] < 1e-6`) map cleanly to `c_max = 1.0`, preventing zero or near-degenerate penalties.

**Penalty Lemma Re-Proof (pairwise-capacity mode):**
*Claim:* If `allow_defer = True`, `cost_vec[k] ≥ 0` for all `k`, `κ_A > 1`, `κ_B > 1`, and `c_max` follows the §9.1 rule above (`c_max = 1.0` if `max_k cost_vec[k] < 1e-6`, else `max_k cost_vec[k]`), then every global minimiser of `E(x)` is feasible and attains `E(x) = Σ_k cost_vec[k] x_k`.

*Proof:* Note first that in both regimes (`max_k cost_vec[k] ≥ 1e-6` where `cost_vec[k] ≤ c_max`, and `max_k cost_vec[k] < 1e-6` where `cost_vec[k] < 1e-6 < 1.0 = c_max`), the bound `0 ≤ cost_vec[k] ≤ c_max` holds for all `k` with `c_max > 0`. Let `x ∈ {0, 1}^n` be any infeasible assignment:
1. *Empty job group* (`∃ i: Σ_{k ∈ G_i} x_k = 0`): set `x_{i,DEFER} ← 1`. DEFER participates in no capacity constraint (`Δcap = 0`), the assignment penalty on `G_i` drops from `A` to `0`, and economic cost increases by `cost_{i,DEFER} ≤ c_max`. Thus `ΔE ≤ c_max - A = (1 - κ_A) c_max < 0` (and when `max_k cost_vec[k] < 1e-6`, strictly `ΔE < 1e-6 - κ_A < 0`), reducing violated constraints by 1.
2. *Over-selected job group* (`∃ i: m = Σ_{k ∈ G_i} x_k ≥ 2`): unset one selected variable `x_k` in `G_i`. Economic cost changes by `-cost_vec[k] ≤ 0`, pairwise capacity terms cannot increase (`Δcap ≤ 0`), and the assignment penalty changes by `A[(m-2)^2 - (m-1)^2] = -A(2m - 3) ≤ -A < 0`. Thus `ΔE ≤ -A < 0` with no new violation created.
3. *All job groups are one-hot, and at least one backend `j` violates capacity* (`Σ_{i: x_{ij}=1} q_i > Q_j`): in pairwise-exact mode, every capacity-violating subset contains at least one conflicting pair `(i, i', j)` with `x_{ij} = x_{i'j} = 1`. Reassigning job `i` from backend `j` to `DEFER` (`x_{ij} ← 0, x_{i,DEFER} ← 1`) keeps `G_i` one-hot (`Δassign = 0`), removes at least one conflicting pair (`Δcap ≤ -B`, creating none), and changes economic cost by `cost_{i,DEFER} - cost_{ij} ≤ c_max`. Thus `ΔE ≤ c_max - B = (1 - κ_B) c_max < 0`.

Since each step strictly decreases `E(x)` on finite `{0, 1}^n`, no infeasible state can be a global minimiser. On feasible states all penalty terms vanish, giving `E(x) = Σ_k cost_vec[k] x_k`. ∎

**Explicit non-coverage of slack mode:** This proof does **not** hold for slack-encoded capacity (`u + s - Q_j`), where flipping `x_{ij}` without updating slack bits can leave a nonzero residual `(u + s - Q_j)^2` and single-variable flips can raise energy. Slack mode is validated exhaustively over `2^n` states in Gate 3 and with the offline tuner `tune_penalties`.

**Explicit counterexample to pairwise capacity exactness (`Q_j = 5`, `q = [2, 2, 2]`):**
Consider a backend with capacity `Q_j = 5` and three jobs `i ∈ {0, 1, 2}` each having demand `q_i = 2` on `j`:
- Every pair satisfies `q_i + q_{i'} = 2 + 2 = 4 ≤ 5 = Q_j`, so pairwise encoding adds **zero** capacity penalty terms (`B x_{ij} x_{i'j}` is absent).
- Yet assigning all three jobs to `j` requires `q_0 + q_1 + q_2 = 6 > 5 = Q_j`, violating capacity with zero QUBO penalty.
- Consequently, `capacity_pairwise_is_exact` MUST return `False`, `plan_capacity_encoding` MUST reject `"pairwise"` and select `"slack"` with `L_j = ceil(log2(5 + 1)) = 3` slack bits (weights `1, 2, 4`), and `qubit_count` MUST include those 3 slack qubits. (Similarly, G-D with `Q_j = 3` and four unit-demand jobs also fails pairwise exactness and selects `"slack"`.)

### 2.5 Ising Mapping Re-Derivation (§5.7, §9.2)

Write `E(x) = Σ_k a_k x_k + Σ_{k < l} b_{kl} x_k x_l + c_0` where `a_k = Q[k, k]`, `b_{kl} = Q[k, l]`, `c_0 = offset`. Substituting `x_k = (1 - z_k)/2`:
```text
E(z) = c_0 + Σ_k (a_k / 2)(1 - z_k) + Σ_{k < l} (b_{kl} / 4)(1 - z_k - z_l + z_k z_l)
     = [ c_0 + Σ_k a_k / 2 + Σ_{k < l} b_{kl} / 4 ]
       + Σ_k [ -a_k / 2 - (1/4) Σ_{l ≠ k} b_{kl} ] z_k
       + Σ_{k < l} (b_{kl} / 4) z_k z_l
```
Matching `H_P = Σ_k h_k Z_k + Σ_{k < l} J_{kl} Z_k Z_l + offset_ising · I`:
- `h_k = -a_k / 2 - (1/4) Σ_{l ≠ k} b_{kl}` (with `b_{kl} = Q[min(k, l), max(k, l)]`)
- `J_{kl} = b_{kl} / 4` (`k < l`)
- `offset_ising = c_0 + Σ_k a_k / 2 + Σ_{k < l} b_{kl} / 4`

### 2.6 Golden Vectors Recalculated Independently (§9.2, §9.3)

All four golden vectors and edge-case specs are stored in `tests/golden/r1_golden_vectors.json` and independently verified in `tests/test_r1_review_math.py`:

- **G-A (assignment):** 1 job, 3 variables `(a, b, DEFER)`, `cost = (0.0, 0.3, 0.9)`, `c_max = 0.9`, `κ_A = 2 ⇒ A = 1.8`. `Q_diag = (-1.8, -1.5, -0.9)`, `Q_{k<l} = 3.6`, `offset = 1.8`. Energies: `(1,0,0)=0.0`, `(0,1,0)=0.3`, `(0,0,1)=0.9`, `(0,0,0)=1.8`, `(1,1,0)=2.1`, `(1,1,1)=8.4`.
- **G-B (pairwise capacity):** 2 jobs, 1 option each on backend `b` (`Q_j = 1, q = 1`) + DEFER. Variables `(x_0: j0→b, x_1: j0 DEFER, x_2: j1→b, x_3: j1 DEFER)`, shifted costs `(0.0, 0.3, 0.0, 0.3)`, `c_max = 0.3`, `κ_A = κ_B = 2.0 ⇒ A = B = 0.6`.
  - `Q = [[-0.6, 1.2, 0.6, 0.0], [0, -0.3, 0, 0], [0, 0, -0.6, 1.2], [0, 0, 0, -0.3]]`, `offset = 1.2`.
  - Exhaustive 16-state evaluation:
    - `(1, 0, 0, 1)` (job 0 → `b`, job 1 → `DEFER`): `0.3` *(feasible)*
    - `(0, 1, 1, 0)` (job 0 → `DEFER`, job 1 → `b`): `0.3` *(feasible)*
    - `(0, 1, 0, 1)` (both `DEFER`): `0.6` *(feasible)*
    - `(1, 0, 1, 0)` (both on `b`, capacity conflict `B = 0.6`): `0.6` *(infeasible)*
    - Remaining 12 one-hot-violating states: energies in `{0.6, 0.9, 1.2, 1.5, 2.4}`.
  - The minimum energy value `0.3` is **attained by two symmetric feasible assignments** — `(1, 0, 0, 1)` and `(0, 1, 1, 0)` — and every global minimiser is feasible.
- **G-C (Ising):** `n = 2`, `Q = [[1, 2], [0, -1]]`, `offset = 0.5`. Formula gives `h = (-1.0, 0.0)`, `J_01 = 0.5`, `offset_ising = 1.0`. Energies for `(0,0),(0,1),(1,0),(1,1)` are `(0.5, -0.5, 1.5, 2.5)` in both QUBO and Ising forms.
- **G-D (slack capacity):** Backend `Q_j = 3`, 4 jobs (`q = 1`) + DEFER each + `L = 2` slack bits `w = [1, 2]` (`n = 10`, `2^10 = 1024` states), shifted costs `(0.0, 0.5)*4 + (0, 0)`, `A = B = 1.0`. Exhaustive check over all `1024` states verifies:
  1. Complete QUBO energy `xᵀ Q x + offset` matches `economic + assignment_penalty + slack_capacity_penalty` (`< 1e-12`).
  2. Assignment penalty vanishes iff all 4 job groups are one-hot (`16 × 4 = 64` states).
  3. One-hot and `used_capacity ≤ 3` holds for `15 × 4 = 60` states (`feasible_mask()`).
  4. Slack penalty vanishes iff `used_capacity ≤ 3` and `s = s_0 + 2 s_1 = 3 - used_capacity`, yielding `15` consistent feasible states (`consistent_mask()`), on all of which `E(x) = economic(x)`.
  5. `capacity_pairwise_is_exact` returns `False`.

---

## 3. Interface Consistency (§14.1, §14.3, §14.4, §14.6)

- All binding signatures in §14.3 (`eligible_options`, `plan_capacity_encoding`, `qubit_count`, `build_instance`, `capacity_pairwise_is_exact`, `check_allocation`, `feasible_mask_bits`), §14.4 (`raw_cost_matrix`), §9.1 (`VarRef`, `QuboProblem`, `QuboBuilder`, `bits_matrix`, `add_squared_linear`, `tune_penalties`, `brute_force_oracle`), and §9.2 (`IsingProblem`, `qubo_to_ising`, `ising_energies`, `pauli_terms`) match V2 verbatim.
- **Slack-aware window selection (§14.3):** `build_instance` recomputes `qubit_count` (including slack bits from `plan_capacity_encoding`) for the entire tentative window before accepting each candidate job.
- **Dtypes:** `Q` `(n, n) float64` upper-triangular, `h` `(n,) float64`, `J` `(n, n) float64` strictly upper-triangular, `bits_matrix(n)` `(2^n, n) uint8`.
- **Contract changes proposed:** None.

---

## 4. Computational Cost and Memory Model Clarification (from `calibration.json`)

- **Phase 0 measured RSS delta vs. analytical peak working-memory model (§5.9, §12.6):**
  - `calibration.json` reports `resource.getrusage(RUSAGE_SELF).ru_maxrss` deltas (`peak_rss_mb - baseline_rss_mb`) from single isolated subprocess probes at `n ∈ {6, 9, 12, 14}`, `g = 24`.
  - Because `ru_maxrss` only tracks OS-level resident page high-water marks (which can reuse freed Python/NumPy allocator pages or omit sub-page transient buffers), the small single-run `numpy` RSS delta (`0.016 MiB` at `n = 14`, on a `286.8 MiB` process baseline) is **an empirical sanity check on that probe, not a universal upper bound** on working memory across arbitrary allocations or workloads.
  - By contrast, the §5.9 / `memory_estimate_bytes` model estimates the **explicit array working-set footprint** (`w_sim · 16 · 2^n + [backprop] · g · 16 · 2^n + 3 · 8 · 2^n + n · 2^n`), yielding `1.34 MiB` (`numpy`) and `7.59 MiB` (`pennylane_backprop`, which adds a `~120 MiB` PennyLane+Torch autograd import step bringing peak process RSS to `~409.6 MiB`) at `n = 14, g = 24`.
  - At `QUBIT_CAP_HARD = 14`, `2^14 = 16,384` states (`bits_matrix(14)` = `224 KiB`, `energies()` = `128 KiB`), both the analytical working-set estimate and observed single-process RSS remain well below `MEM_CEILING_MB = 512 MiB` and 16 GB system RAM.
- **Wall-clock cost for Gate 3:** Exhaustive tests (`2^12 = 4096` states × 200–500 instances, plus 1,000 window checks) take `< 5 s` on CPU, fitting comfortably within the laptop budget.

---

## 5. Reproducibility

- Random tests and offline tuning use explicit `np.random.Generator` streams seeded via `qrapid.core.seeding`.
- Golden vectors G-A..G-D, `c_max` edge cases, and the `(Q_j=5, q=[2,2,2])` counterexample are stored in `tests/golden/r1_golden_vectors.json`.
- `QuboProblem.var_index` ordering is deterministic (window job order → sorted eligible options → DEFER → slack backends by index, LSB-to-MSB).
- `PenaltyConfig.tune` defaults to `False`; online calls never invoke `tune_penalties` or `brute_force_oracle`.

---

## 6. Scientific Validity

- **Oracle / privileged info:** `brute_force_oracle` and `tune_penalties` compute exact global optima over `2^n` states; they are restricted to Gate 3 verification, offline Track-A sensitivity studies, and evaluation metrics. Agent states (`ddqn_state`) receive only analytic bounds `e_lb, e_ub` (§9.1) — never `e_min` or `oracle_objective`.
- **What Phase 3 outputs support:** exact QUBO/Ising equivalence, exact pairwise-mode feasible-optimum preservation for `κ > 1`, and exhaustive verification of slack-mode encoding on small instances (`n ≤ 14`).
- **What Phase 3 outputs do NOT support:** any claim about VQE/QAOA convergence, RL orchestration quality, or scalability beyond `n ≤ 14`.

---

## 7. Open Risks and Decision

- **Open Risks:**
  1. In slack-encoded capacity instances, `κ = 2` is not covered by the pairwise Lemma; Gate 3 measures and records empirical exactness rates on slack instances in `docs/FINDINGS.md` and verifies offline tuning behaviour without modifying tests.
  2. `build_instance` caps windows at `N_w ≤ 4` jobs, so each backend has at most `4` candidate jobs in a window, yielding at most `2^{N_w} ≤ 2^4 = 16` **subsets** to inspect in `capacity_pairwise_is_exact` (cheap and exact).

- **Decision:** `PROCEED` *(Human-approved; Phase 3 remains gated on Phase 2 completion and `make gate-2` passing)*
- **Reviewer:** Human-approved by repository owner
- **Date:** `2026-12-16`
