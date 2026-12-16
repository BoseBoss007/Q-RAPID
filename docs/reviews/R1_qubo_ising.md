# Design Review R1 — Allocation Model, QUBO Builder, and Ising Mapping

- **Status:** Awaiting human sign-off (Phase 0 & Phase 1 complete; prepared prior to Phase 3 coding)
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
- `tests/golden/` (G-A through G-D JSON vectors) and `tests/test_phase3_allocation_qubo_ising.py`.

*(Note per §21.3: Phase 2 — simulator, noise, traces, splits, and baseline schedulers — will be implemented first once Phase 1 is committed, and Phase 3 begins only after `make gate-2` is green AND this review carries `Decision: PROCEED`.)*

---

## 2. Mathematical Correctness (Independent Re-Derivations)

### 2.1 Bit Ordering and Spin Convention (§14.1)

- **MSB-first ordering:** For `n` binary variables `x_0, ..., x_{n-1}`, basis-state index `b ∈ {0, ..., 2^n - 1}` encodes `x_k = (b >> (n - 1 - k)) & 1`. Variable `0` is the most significant bit (`b` row ordering matches PennyLane's `qml.probs(wires=range(n))`).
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
Hence shifting makes `cost_vec ≥ 0` (required by the penalty Lemma) without changing relative objectives across any feasible assignments.

### 2.3 QUBO Expansion (§5.6, §9.1)

For binary variables `x_k ∈ {0, 1}` (`x_k^2 = x_k`), `E(x) = xᵀ Q x + offset` with upper-triangular `Q`:

1. **Economic term:** `Q[k, k] += cost_vec[k]`.
2. **One-hot assignment penalty:**
   ```text
   A (1 - Σ_{k ∈ G} x_k)^2
     = A (1 - 2 Σ_{k ∈ G} x_k + Σ_{k ∈ G} x_k^2 + 2 Σ_{k < l ∈ G} x_k x_l)
     = A + Σ_{k ∈ G} (-A) x_k + Σ_{k < l ∈ G} (2A) x_k x_l
   ```
   Updates: `Q[k, k] += -A`, `Q[k, l] += 2A` (`k < l`), `offset += A`.
3. **Pairwise capacity penalty** (used when `capacity_pairwise_is_exact` is `True`): for local backend `j` and `i < i'` with `q_i + q_i' > Q_j`: `Q[k_{ij}, k_{i'j}] += B`.
4. **Binary slack capacity penalty** (`add_squared_linear`, used when pairwise is not exact): with slack bits `L_j = ceil(log2(Q_j + 1))` and weights `w_{jb} = 2^b`,
   ```text
   B (Σ_k w_k x_k - T)^2
     = B T^2 + Σ_k B (w_k^2 - 2 T w_k) x_k + Σ_{k < l} (2 B w_k w_l) x_k x_l,  T = Q_j.
   ```
   Since `Σ_{b=0}^{L_j - 1} 2^b s_{jb}` covers all integers in `[0, 2^{L_j} - 1] ⊇ [0, Q_j]`, for any used capacity `u ∈ [0, Q_j]` there exists a unique slack bitstring `s = Q_j - u` yielding zero penalty; any `u > Q_j` gives `u + s - Q_j ≥ 1`, incurring penalty `≥ B`.

### 2.4 Penalty Lemma Re-Proof and Scope Limits (§5.6)

**Claim (pairwise-capacity mode):** If `allow_defer = True`, `cost_k ≥ 0` for all `k`, `κ_A > 1`, `κ_B > 1`, and `c_max = max(max_k cost_k, 1e-6)` (`A = κ_A c_max`, `B = κ_B c_max`), then every global minimiser of `E(x)` is feasible and attains `E(x) = Σ_k cost_vec[k] x_k`.

**Proof:** Let `x ∈ {0, 1}^n` be any infeasible assignment. Consider three exhaustive cases:
1. *Empty job group* (`∃ i: Σ_{k ∈ G_i} x_k = 0`): set `x_{i,DEFER} ← 1`. DEFER participates in no capacity constraint, so `Δcap = 0`. Assignment penalty on `G_i` drops from `A(1-0)^2 = A` to `0`, and economic cost increases by `cost_{i,DEFER} ≤ c_max`. Thus `ΔE ≤ c_max - A = (1 - κ_A) c_max < 0`, and the number of violated constraints strictly decreases by 1.
2. *Over-selected job group* (`∃ i: m = Σ_{k ∈ G_i} x_k ≥ 2`): unset one selected variable `x_k` in `G_i`. Economic cost changes by `-cost_k ≤ 0`, pairwise capacity terms cannot increase (`Δcap ≤ 0`), and the assignment penalty changes by `A[(m-2)^2 - (m-1)^2] = -A(2m - 3) ≤ -A < 0`. Thus `ΔE ≤ -A < 0`, no new violation is created, and `m` drops by 1.
3. *All job groups are one-hot, and at least one backend `j` violates capacity* (`Σ_{i: x_{ij}=1} q_i > Q_j`): in pairwise-exact mode, every capacity-violating subset contains at least one conflicting pair `(i, i', j)` with `x_{ij} = x_{i'j} = 1`. Reassigning job `i` from backend `j` to `DEFER` (`x_{ij} ← 0, x_{i,DEFER} ← 1`) keeps `G_i` one-hot (`Δassign = 0`), eliminates at least one conflicting pair (`Δcap ≤ -B`, adding zero conflicts), and changes economic cost by `cost_{i,DEFER} - cost_{ij} ≤ c_max`. Thus `ΔE ≤ c_max - B = (1 - κ_B) c_max < 0`.

Since each step strictly lowers `E(x)` and the state space `{0, 1}^n` is finite, no global minimiser can be infeasible. On feasible states all penalty terms vanish, leaving `E(x) = Σ_k cost_vec[k] x_k`. ∎

**Explicit limitation (slack mode):** This proof does **not** extend to slack-encoded capacity (`u + s - Q_j`), where changing `x_{ij}` without simultaneously adjusting slack bits can leave a nonzero residual `(u + s - Q_j)^2` and single-variable changes can increase energy. Slack mode is therefore validated exhaustively over all `2^n` states (G-D and random capacities `Q_j ∈ {1..7}` in Gate 3) and via the offline tuner `tune_penalties`.

### 2.5 Ising Mapping Re-Derivation (§5.7, §9.2)

Write `E(x) = Σ_k a_k x_k + Σ_{k < l} b_{kl} x_k x_l + c_0` where `a_k = Q[k, k]`, `b_{kl} = Q[k, l]`, `c_0 = offset`. Substituting `x_k = (1 - z_k)/2`:
```text
E(z) = c_0 + Σ_k (a_k / 2)(1 - z_k) + Σ_{k < l} (b_{kl} / 4)(1 - z_k - z_l + z_k z_l)
     = [ c_0 + Σ_k a_k / 2 + Σ_{k < l} b_{kl} / 4 ]
       + Σ_k [ -a_k / 2 - (1/4) Σ_{l ≠ k} b_{kl} ] z_k
       + Σ_{k < l} (b_{kl} / 4) z_k z_l
```
Matching coefficients of `H_P = Σ_k h_k Z_k + Σ_{k < l} J_{kl} Z_k Z_l + offset_ising · I`:
- `h_k = -a_k / 2 - (1/4) Σ_{l ≠ k} b_{kl}` (with `b_{kl} = Q[min(k, l), max(k, l)]`)
- `J_{kl} = b_{kl} / 4` (`k < l`)
- `offset_ising = c_0 + Σ_k a_k / 2 + Σ_{k < l} b_{kl} / 4`

### 2.6 Golden Vectors (§9.2, §9.3)

- **G-A (assignment):** 1 job, 3 variables `(a, b, DEFER)`, `cost = (0.0, 0.3, 0.9)`, `c_max = 0.9`, `κ_A = 2 ⇒ A = 1.8`. `Q_diag = (-1.8, -1.5, -0.9)`, `Q_{k<l} = 3.6`, `offset = 1.8`. Expected energies: `(1,0,0)=0.0`, `(0,1,0)=0.3`, `(0,0,1)=0.9`, `(0,0,0)=1.8`, `(1,1,0)=2.1`, `(1,1,1)=8.4`.
- **G-B (pairwise capacity):** 2 jobs, 1 option each on backend `b` (`Q_j = 1, q = 1`) + DEFER. Shifted costs `(0, 0.3, 0, 0.3)`, `A = B = 0.6`. Energies: `(1,0,1,0)=0.6`, `(1,0,0,1)=0.3`, `(0,1,1,0)=0.3`, `(0,1,0,1)=0.6`; unique feasible minimum `0.3`.
- **G-C (Ising):** `n = 2`, `Q = [[1, 2], [0, -1]]`, `offset = 0.5`. Expected: `h = (-1.0, 0.0)`, `J_01 = 0.5`, `offset_ising = 1.0`, energies `(0,0),(0,1),(1,0),(1,1) → (0.5, -0.5, 1.5, 2.5)`.
- **G-D (slack capacity):** 1 backend `Q_j = 3`, 4 jobs (`q = 1`) + DEFER each + `L = 2` slack bits (`n = 10`). Exhaustive check over all `2^10 = 1024` states: `capacity_pairwise_is_exact == False`, slack penalty `0 ⇔ Σ_i x_i ≤ 3` and `s = 3 - Σ_i x_i`.

No discrepancies found between §5.6–§5.7 and §9.1–§9.3.

---

## 3. Interface Consistency (§14.1, §14.3, §14.4, §14.6)

- All binding signatures in §14.3 (`eligible_options`, `plan_capacity_encoding`, `qubit_count`, `build_instance`, `capacity_pairwise_is_exact`, `check_allocation`, `feasible_mask_bits`), §14.4 (`raw_cost_matrix`), §9.1 (`VarRef`, `QuboProblem`, `QuboBuilder`, `bits_matrix`, `add_squared_linear`, `tune_penalties`, `brute_force_oracle`), and §9.2 (`IsingProblem`, `qubo_to_ising`, `ising_energies`, `pauli_terms`) will be implemented verbatim.
- **Slack-aware window selection (§14.3):** `build_instance` recomputes `qubit_count` (including slack bits from `plan_capacity_encoding`) for the *entire* tentative window when considering each candidate job, preventing the V1 bug where slack qubits could push `n > qubit_cap`.
- **Dtypes:** `Q` `(n, n) float64` upper-triangular, `h` `(n,) float64`, `J` `(n, n) float64` strictly upper-triangular, `bits_matrix(n)` `(2^n, n) uint8`.
- **Contract changes proposed:** None.

---

## 4. Computational Cost (from `calibration.json`)

- At `QUBIT_CAP_HARD = 14`, `2^14 = 16,384` states:
  - `bits_matrix(14)` is `(16384, 14) uint8` (`224 KiB`); `energies()` (`float64`) is `128 KiB`.
  - Phase 0 `calibration.json` measured `numpy` peak RSS delta at `n = 14` as `0.016 MiB` (model estimate `1.34 MiB`, ceiling `512 MiB`).
  - Gate 3 exhaustive checks (200–500 instances with `n ≤ 12`, `2^12 = 4096` states, plus 1,000 window-property instances) take `< 5 s` total on CPU.
- **Conclusion:** Easily fits the 16 GB MacBook Air M2 budget.

---

## 5. Reproducibility

- Every random test and offline tuner uses explicit `np.random.Generator` seeded via `qrapid.core.seeding`.
- Golden vectors G-A..G-D are stored as immutable JSON under `tests/golden/`.
- `QuboProblem.var_index` ordering is deterministic (window job order → sorted eligible options → DEFER → slack backends ordered by index, LSB-to-MSB bit order).
- `PenaltyConfig.tune` defaults to `False`; online calls never invoke `tune_penalties` or `brute_force_oracle`.

---

## 6. Scientific Validity

- **Oracle / privileged info:** `brute_force_oracle` and `tune_penalties` compute exact global optima over `2^n` states; they are restricted to Gate 3 verification, offline Track-A sensitivity studies, and evaluation metrics. Agent states (`ddqn_state`) only receive the analytic bounds `e_lb, e_ub` (§9.1) — never `e_min` or `oracle_objective`.
- **What Phase 3 outputs support:** exact QUBO/Ising equivalence, exact pairwise-mode feasible-optimum preservation for `κ > 1`, and exhaustive verification of slack-mode encoding on small instances (`n ≤ 14`).
- **What Phase 3 outputs do NOT support:** any claim about VQE/QAOA convergence, RL orchestration quality, or scalability beyond `n ≤ 14`.

---

## 7. Open Risks and Decision

- **Open Risks:**
  1. In slack-encoded capacity instances, `κ = 2` is not theoretically guaranteed by the pairwise Lemma; Gate 3 will measure and record the empirical exactness rate on slack instances and flag any failures to `docs/FINDINGS.md` without altering the test.
  2. `capacity_pairwise_is_exact` evaluates subsets up to `16` jobs per backend; `build_instance` windows are `≤ 4` jobs (so `≤ 16` subsets), keeping the check exact and fast.

- **Decision:** `PENDING` *(Human must set `PROCEED` or `REVISE` before Phase 3 coding starts)*
- **Reviewer:** `<human>`
- **Date:** `<YYYY-MM-DD>`
