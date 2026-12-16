# Supplementary Design Review R1 — Allocation Model, QUBO Construction, and Ising Mapping

- **Supplement to:** `docs/reviews/R1_qubo_ising.md` (existing R1 approval at commit `767fca3` is preserved unchanged)
- **Approved Baseline:** `87e9e29ab7405d068c6590d1cb630b9b550f2a1c` (Phase 2 review candidate `d538882fd88d4f5260072072fb068427e9075d06` + `PHASE2_HUMAN_SIGNOFF.md` + approved `DEV-001`/`DEV-002`; `gate-2-green` preserved at `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`)
- **Plan References:** `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` §5.1–§5.3, §5.6–§5.9, §7.4–§7.5, §9.1–§9.4, §14.1, §14.3–§14.4, §14.6, §19.2, §20 (Gate 3)

---

## Gap Assessment of Existing `R1_qubo_ising.md` vs. V2 §19.2

`docs/reviews/R1_qubo_ising.md` already rigorously derives and verifies MSB-first bit ordering, `x = (1 - Z)/2` Ising conversion, per-job cost shifting, `c_max` edge cases, the pairwise-capacity Penalty Lemma and slack non-coverage caveat, the `(Q_j=5, q=[2,2,2])` counterexample, golden vectors G-A through G-D, and Phase 0 memory clarification. However, it omitted:
1. Full derivation of the Layer-B allocation objective (`raw_cost[i][o]`, `defer_cost[i]`, signed `P̂`, `Û`, `Ê`, `Q̂`, `L̂`, `p_viol`), binary variable `VarRef` layout, slack-aware window selection (`build_instance`), and the complete `E_ref` calibration provenance, validation rules, and reproducibility metadata.
2. Complete slack-mode mathematical analysis establishing the **conditional** multi-bit global-optimum preservation proof (explicitly stating all six required assumptions), distinguishing exact capacity representation (`consistent_mask`) from global-optimum preservation and single-bit local-search behaviour, providing explicit counterexamples (`q=2` strict 1-flip trap, `q=1` 1-flip plateaus, `global_budget` and `allow_defer=False` global failures, and `κ ≤ 1` failure), and assessing impact on downstream VQE/QAOA optimization.
3. Explicit separation of already-completed Phase 0–2 / R1 reference tests, clearly labelled **exploratory** pre-Phase-3 Python checks (with deterministic reproduction specs), and **planned** Phase 3 / Gate 3 production tests.
4. Full per-symbol interface reconciliation against V2 §14.3–§14.4, §9.1–§9.2, and Phase 2 `envs/backends.py` (`estimate_option_from_state`), plus the complete R1 review checklist.

This supplementary document fills those gaps without modifying or duplicating the prior R1 approval.

---

## A. Mathematical Derivation

### A.1 Window, Binary Variables, and `VarRef` Layout (§5.1, §9.1, §14.3)

Given queued jobs ordered by `policy` (`fcfs`, `edf`, `priority_edf`) and candidate backends `B_local` (`provisioned and available`), `build_instance` selects a window of `N_w` jobs (`1 ≤ N_w ≤ 4` bounded by `qubit_cap`). Each job `i ∈ {0, ..., N_w - 1}` has pruned eligible options `E_i` (`|E_i| ≤ MAX_ELIGIBLE_PER_JOB = 3`) and (when `allow_defer = True`) a `DEFER` option (`opt = -1`).

- **Assignment variables:** `x_{io} ∈ {0, 1}` for `o ∈ {0, ..., |E_i| - 1}` and `x_{i,DEFER} ∈ {0, 1}` (member of job group `G_i`). Variables are contiguous per job `i` in window order.
- **Slack variables:** For each local backend `j ∈ S` whose capacity class is `"slack"` (i.e. total demand of jobs having an option on `j` exceeds `capacity[j]` AND `capacity_pairwise_is_exact` is `False`), allocate `L_j = ceil(log2(capacity[j] + 1))` binary variables `s_{jb} ∈ {0, 1}` (`b = 0, ..., L_j - 1`) with weights `2^b`, ordered after all `x`-variables by backend index then bit `b`.
- **Total qubit count:**
  ```text
  n = Σ_{i=0}^{N_w - 1} (|E_i| + 1[allow_defer]) + Σ_{j ∈ S} ceil(log2(capacity[j] + 1))
  ```
  `build_instance` recomputes `qubit_count` for the *entire tentative window* before admitting each job (since adding a job can change a backend's capacity class from `"none"` to `"pairwise"` or `"slack"`), guaranteeing `n ≤ qubit_cap`.

### A.2 Allocation Objective (`raw_cost[i][o]` and `defer_cost[i]`, §5.3) and `E_ref` Policy

For each job `i` and eligible option `o ∈ E_i` on backend `j` (filtered by §7.4 hard checks + §5.2 chance constraints `p_late ≤ τ_late, p_fid ≤ τ_fid, p_budget ≤ τ_budget` via Phase 2 `estimate_option_from_state` in `src/qrapid/envs/backends.py`):
```text
S_i = max(1, deadline_tick_i - now_tick)
Ĉ   = client_cost / budget_i                                      (expected client cost ratio)
L̂   = clip((completion_tick - now_tick) / S_i, 0.0, 1.5)          (continuous latency preference)
Ê   = energy / E_ref                                              (normalised execution energy; E_ref > 0)
Q̂   = 1.0 - est_fidelity                                          (quality preference beyond SLA floor)
P̂   = clip(provider_profit / max(1e-9, client_cost), -1.0, +1.0)  (SIGNED margin; negative preserved)
Û   = (slots_j - free_slots_after) / max(1, slots_j)              (consolidation bonus in [0, 1])
```
Planned cost of option `(i, o)` and `DEFER`:
```text
raw_cost[i][o] = α·Ĉ + β·L̂ + γ·Ê + δ·Q̂ + ε·p_viol − η·P̂ − ζ·Û
defer_cost[i]  = 1.0 + 0.5 · (prio_i - 1) / 2.0 + 0.5 · min(1.0, max(0, now_tick - arrival_tick_i) / max(1, deadline_tick_i - arrival_tick_i))
```
Key invariants:
1. `p_viol` is the **only** SLA-risk penalty in planning (no second `V̂` proxy).
2. Negative `provider_profit` yields `P̂ < 0`, so `−η·P̂ > 0` *increases* `raw_cost` relative to zero profit.
3. `defer_cost[i] ≥ 1.0` always (while `raw_cost[i][o]` can be positive or negative depending on `−η·P̂ − ζ·Û`).

**Verification of `cost_vec`, `DEFER` inclusion, and `0 ≤ cost_vec[k] ≤ c_max` (§9.1):**
Per V2 §9.1, for every job group `G_i` (consisting of all pruned eligible options `E_i` plus `DEFER` when `allow_defer = True`), `raw[k]` assigns `raw_cost[i][o]` to each option `o ∈ E_i` and `defer_cost[i]` to `DEFER`. The per-job shift defines `s_i = min_{k ∈ G_i} raw[k]` over **both** eligible options and `DEFER`, setting `cost_vec[k] = raw[k] - s_i` for `k ∈ G_i` (and `0.0` on slack bits), with `cost_offset = Σ_i s_i`. Consequently:
- Every `x`-variable (including `DEFER`) is included in `cost_vec` and satisfies `cost_vec[k] ≥ 0.0` (even when `raw_cost[i][o] < 0`).
- Under §9.1 (`raw_max = max(cost_vec)`, `c_max = 1.0 if raw_max < 1e-6 else raw_max`), `0.0 ≤ cost_vec[k] ≤ c_max` holds **identically for all `k`** (both when `raw_max ≥ 1e-6`, giving `c_max = raw_max`, and when `raw_max < 1e-6`, giving `c_max = 1.0 > raw_max`).
- Therefore, provided `raw_cost` and `defer_cost` entries are finite, **both bounds needed in the penalty proofs hold by construction**: `cost_vec[i, DEFER] ≤ c_max` and `cost_vec[i, DEFER] - cost_vec[i, j] ≤ cost_vec[i, DEFER] - 0 ≤ c_max`.

#### `E_ref` Provenance, Units, Scientific Defensibility, and Implementation Policy

1. **Exact calibration provenance and calculation:**
   - Stored in `calibration.json` (`simulator_calibration.E_ref = 58.504893162803455`, `status = "calibrated_phase_2"`).
   - Generated by `scripts/calibrate_timing.py:run_calibration()` invoking `calibrate_arrival_rate(cat, target_util=0.7, seed=0)` (`lambda_base = 1.85`) and then `calibrate_profit_scale(cat, arrival_rate=1.85, seed=0)` (`src/qrapid/envs/qaas_sim.py:712-762`).
   - Inside `calibrate_profit_scale`, `_fcfs_calibration_run()` (`qaas_sim.py:596-650`) executes **5 independent `steady` traces** (`configs/scenarios/steady.yaml`, `split="train"`, `seeds = 100..104`, `horizon_ticks = 120`, `arrival_rate_base = 1.85`, `depth_median = 75.0`, `shots ∈ [2000, 20000]`) on `configs/backends/catalog_default.yaml` (`qpu_hifi` `energy_per_s = 0.80`, `qpu_mid` `0.80`, `sim_cloud` `0.30`, `hpc_classical` `0.20`) under `QaaSSimulator(..., refund_fraction=0.5, energy_price=0.10)`, `FixedProvisioner(level=1)`, and `schedule_fcfs` (`dispatch_delay_ticks = 0.0`).
   - For each completed job `r`, `job_energy = max(0.0, (r.end_tick - r.start_tick) * 60.0) * catalog[r.backend_idx].energy_per_s` (`qaas_sim.py:635-638`), matching `QaaSSimulator.execute()` (`qaas_sim.py:318-320`) and planning `estimate_option_from_state()` (`energy = mean_exec_s * spec.energy_per_s`, `backends.py:211`).
   - Within each run `k`, `median_job_energy` is computed (`qaas_sim.py:649`). Across the 5 runs, `E_ref = max(1.0, median(median_job_energies)) = 58.504893162803455` (`qaas_sim.py:743`). It is a **median of within-run medians** floored at `1.0` — not a mean, maximum, or per-tick total (whereas `E_scale = 71.49755977418533` in `qaas_sim.py:740-742` is the median per-tick energy total for PPO reward `Ê_t`).

2. **Units:** Neither V2 §7.2 nor `catalog_default.yaml` attaches physical SI units (e.g., Watts or Joules) to `energy_per_s`. Per `ADR-0001`, all default energy parameters are synthetic modelling constants (`energy_price = 0.10` in `configs/default.yaml`). Consequently, `energy` and `E_ref` are measured in **synthetic model energy units (`exec_s × energy_per_s`)**.

3. **Shared per experiment/catalogue, frozen across evaluation splits:**
   - *Why shared across backends within an experiment:* For two candidate backends `j_1, j_2` serving job `i`, the planning energy difference is `γ · (energy_{i,j1} - energy_{i,j2}) / E_ref`. Using one shared `E_ref` preserves exact physical energy ratios `Ê_{i,j1} / Ê_{i,j2} = energy_{i,j1} / energy_{i,j2}` across heterogeneous backends (`qpu_hifi` vs `sim_cloud` vs `hpc_classical`) while scaling `Ê ~ O(1)` under default `γ = 0.05`. Per-backend `E_ref,j` would rescale every backend's typical job energy to `≈ 1.0`, erasing inter-backend energy differences.
   - *Why frozen across splits (and re-calibrated only per distinct catalogue/experiment):* `58.5049` is specific to `(catalog_default.yaml, steady.yaml)`, not a universal physical constant. Changing `E_ref -> c · E_ref` scales the effective energy weight `γ_eff = γ / c` and shifts execution `raw_cost` relative to `defer_cost >= 1.0` (which does not scale with `E_ref`). Therefore, a trained benchmark system MUST freeze its `train`-calibrated `E_ref` across `train`, `val`, `test`, and `ood` splits (preventing test/OOD leakage and keeping planning weights stationary), while standalone alternative catalogues (e.g. `catalog_ood_topologies.yaml`) or energy sensitivity studies must override or re-calibrate `E_ref` explicitly.

4. **Strict configuration override, precedence, validation, and reproducibility policy:**
   - **Never hardcode `58.5049`** in `src/qrapid/allocation/costs.py` or silently substitute a fallback like `1.0`.
   - **Override/load precedence:** `raw_cost_matrix` checks `defer_inputs.get("E_ref")`. Only when `"E_ref"` is omitted or explicitly `None` does it load `simulator_calibration.E_ref` from `defer_inputs.get("calibration_path", <repo_root>/calibration.json)`. If `"E_ref"` is provided (not `None`), the override takes precedence and calibration is not consulted; if the override is invalid (e.g., `0`, `< 0`, `NaN`, `±inf`, `bool`, non-numeric), it raises `ContractError` immediately without falling back to `calibration.json`. Likewise, if override is omitted/`None` and `calibration.json` (or `simulator_calibration.E_ref`) is missing or invalid, it raises `ContractError` immediately.
   - **Validation rule (fail-fast):** Reject any non-`None` candidate value that is a `bool` (`isinstance(v, bool)`), non-numeric (`not isinstance(v, (int, float, np.number))`), non-finite (`not math.isfinite(float(v))`), zero (`== 0.0`), or negative (`< 0.0`) by raising `ContractError`.
   - **Required calibration metadata for reproducibility:** Every experiment/benchmark run snapshot (`manifest.json` / `config_snapshot.yaml`) must record `E_ref`, `e_ref_source` (`"override"` or path + SHA-256 of `calibration.json`), `e_ref_units = "synthetic_exec_s_times_energy_per_s"`, `frozen_from_split = "train"`, `catalog_hash`, and calibration provenance (`scenario = "steady"`, `lambda_base`, `calibration_seeds = [100..104]`, `provisioner = "FixedProvisioner(level=1)"`, `scheduler = "fcfs"`).

Per-job cost shift (`s_i = min_{k ∈ G_i} raw_cost_flat[k]`, `cost_vec[k] = raw_cost_flat[k] - s_i ≥ 0`, `cost_offset = Σ_i s_i`) preserves the exact ranking of all one-hot allocations (`Σ_{k ∈ G_i} x_k = 1 ∀i`).

### A.3 One-Hot Assignment Penalty, Capacity Encodings, and Penalty Coefficients `A, B` (§5.6, §9.1)

For `x_k ∈ {0, 1}` (`x_k^2 = x_k`):
1. **Economic term:** `Σ_k cost_vec[k] x_k` adds `cost_vec[k]` to `Q[k, k]`.
2. **One-hot assignment penalty:**
   ```text
   A · Σ_i (1 - Σ_{k ∈ G_i} x_k)^2
     = Σ_i [ A - A Σ_{k ∈ G_i} x_k + 2A Σ_{k < l ∈ G_i} x_k x_l ]
   ```
   Diagonal `Q[k, k] += -A`, off-diagonal `Q[k, l] += 2A` (`k < l`), `offset += A` per job.
3. **Pairwise capacity penalty & exactness condition:**
   For local backend `j`, let `I_j` be the jobs in the window with an option on `j`.
   - Class `"none"`: `Σ_{i ∈ I_j} q_i ≤ capacity[j]` (constraint cannot bind; zero penalty terms).
   - Class `"pairwise"`: binding and `capacity_pairwise_is_exact` is `True` — i.e., **every** subset `U ⊆ I_j` with `Σ_{i ∈ U} q_i > capacity[j]` contains at least one pair `{i, i'} ⊆ U` with `q_i + q_{i'} > capacity[j]`. Penalty adds `B · x_{ij} · x_{i'j}` (`Q[k_{ij}, k_{i'j}] += B`) for each conflicting pair `i < i'`.
4. **Binary slack capacity encoding:**
   When `capacity_pairwise_is_exact` is `False` (e.g. `Q_j = 5, q = [2, 2, 2]` or G-D `Q_j = 3, q = [1, 1, 1, 1]`), slack bits `s_{jb}` (`b = 0..L_j-1`, weights `w_{jb} = 2^b`, `L_j = ceil(log2(Q_j + 1))`) enforce:
   ```text
   B · (Σ_{i ∈ I_j} q_i x_{ij} + Σ_{b=0}^{L_j-1} 2^b s_{jb} - Q_j)^2
     = B Q_j^2 + Σ_k B (w_k^2 - 2 Q_j w_k) x_k + Σ_{k < l} (2 B w_k w_l) x_k x_l
   ```
   implemented via `add_squared_linear`.
5. **Penalty coefficients `A, B` and `c_max` (§9.1):**
   `raw_max = max_k cost_vec[k]` (`0.0` if empty); `c_max = 1.0 if raw_max < 1e-6 else raw_max`; `A = κ_A · c_max`, `B = κ_B · c_max` (defaults `κ_A = κ_B = 2.0`).

### A.4 Extended Slack-Mode Mathematical Analysis: Conditional Global Optimality vs. Local Search Failure

We separate three mathematically distinct properties in slack mode:

#### 1. Exact Capacity Representation (`consistent_mask` vs `feasible_mask`)
For any fixed one-hot `x` and slack backend `j`, let `u_j(x) = Σ_{i ∈ I_j} q_i x_{ij}` and `s_j = Σ_{b=0}^{L_j - 1} 2^b s_{jb} ∈ {0, 1, ..., 2^{L_j} - 1}`. Because `L_j = ceil(log2(Q_j + 1))` guarantees `2^{L_j} - 1 ≥ Q_j`, whenever `u_j, Q_j ∈ Z_{>=0}`:
```text
Φ_j(u_j) := min_{s_j ∈ {0,1}^{L_j}} B · (u_j + s_j - Q_j)^2 = B · max(0, u_j - Q_j)^2
```
with zero penalty attained **if and only if** `u_j ≤ Q_j` and `s_j = Q_j - u_j`.
Notice that `feasible_mask` ignores slack bits (`m_i = 1` and `u_j ≤ Q_j`), whereas `consistent_mask` additionally requires `s_j = Q_j - u_j` (so only `1` out of `2^{Σ L_j}` slack assignments is consistent per feasible `x`, e.g. `15` consistent vs `60` feasible states in G-D). Exact capacity representation is necessary, but not by itself sufficient, for global feasible-optimum preservation.

#### 2. Conditional Multi-Bit Global-Optimum Preservation Proof ($\kappa_A, \kappa_B > 1$, hence $\kappa = 2$)
**Conditional Theorem (not universal):** *Every global minimizer $(x^*, s^*)$ of $E(x, s)$ over $\{0, 1\}^n$ in slack mode is feasible (`feasible_mask == True`), slack-consistent (`consistent_mask == True`), and attains raw objective equal to $\min_{x \text{ feasible}} \text{raw\_obj}(x)$ **provided all six assumptions hold**:*
1. `allow_defer = True` (`DEFER` is a zero-capacity option in every job group `G_i`). *(V2 default in `build_instance`, not enforced if caller passes `allow_defer=False`.)*
2. `raw_cost` and `defer_cost` are finite, with `DEFER` included in `G_i`, per-job shifted economic costs `cost_vec[k] = raw[k] - min_{m ∈ G_i} raw[m] ≥ 0`, and §9.1 `c_max` rule (`1.0` if `max(cost_vec) < 1e-6` else `max(cost_vec)`), yielding `0 ≤ cost_vec[k] ≤ c_max` for every `k` including `DEFER`. *(Enforced by V2 §9.1 `QuboBuilder` given finite inputs.)*
3. Backend capacities `Q_j ∈ Z_{>=0}` and assigned job demands `q_i ∈ Z_{>=1}` are positive integers. *(Satisfied by V2 §7.2 `q_i = 1` and `capacity: int64 ≥ 0`; `QuboBuilder` should assert integer `Q_j ≥ 0, q_i ≥ 1` in slack mode.)*
4. Every binding local backend uses exact capacity encoding — specifically `capacity_mode ∈ {"auto", "slack"}` with `L_j = ceil(log2(Q_j + 1))` slack bits whenever `capacity_pairwise_is_exact` is `False` (guaranteeing `2^{L_j} - 1 ≥ Q_j`). *(Enforced by default `capacity_mode = "auto"`, not enforced if overridden to `"pairwise"` on an inexact instance.)*
5. `κ_A > 1` and `κ_B > 1` (`A = κ_A · c_max > c_max`, `B = κ_B · c_max > c_max`; holds at default `κ = 2.0`). *(Default-satisfied, configurable so `κ ≤ 1` negative controls can run.)*
6. No unencoded decoder-only hard constraints bind (`global_budget is None` or non-binding across all subsets, because V2 §9.1 fixes `global_budget_mode = "decoder"`). *(Default-satisfied when `global_budget = None`, not enforced when caller passes a binding `global_budget`.)*

*(Audit against V2 §14.3 `check_allocation`: V2 checks only three hard allocation constraints — one-hot/`allow_defer`, per-backend `demand ≤ capacity`, and `global_budget` — so no other decoder-only constraint exists within `AllocationInstance`. Note, however, that §7.4 hard checks, §5.2 chance constraints, `MAX_ELIGIBLE_PER_JOB = 3` pruning, and `N_w ≤ 4` / `qubit_cap` windowing filter candidates upstream before `AllocationInstance` creation, so QUBO optimality applies strictly to the windowed, pruned `AllocationInstance` rather than the full unwindowed queue.)*

**Proof (joint `(x, s)` multi-bit repair):** Under (3)–(4), `Φ_j(u_j) = B · max(0, u_j - Q_j)^2` is monotonically non-decreasing in `u_j ≥ 0`. Moreover, for any integer overload `a = u_j - Q_j ≥ 1` and integer demand `q_i ≥ 1`, letting `b = max(0, a - q_i) ≤ a - 1`:
```text
Φ_j(u_j) - Φ_j(u_j - q_i) = B (a^2 - b^2) ≥ B (a^2 - (a - 1)^2) = B (2a - 1) ≥ B.
```
Let `(x, s)` be any state that is NOT both feasible and slack-consistent:
- **Case 1 (`x` is feasible, `s` is inconsistent on some backend `j`):** Keep `x` fixed (`Δecon = 0`, `Δassign = 0`) and set `s'_j = Q_j - u_j`. Then `ΔE = -Σ_j cap_pen_j(x, s) ≤ -B < 0`.
- **Case 2 (Some job group `G_i` has `m_i = 0`):** Set `x_{i,DEFER} ← 1` (`s` unchanged). Capacity `u_j` is unchanged (`Δcap = 0`), `Δassign = -A`, and by (2) (`cost_vec` includes `DEFER` and `0 ≤ cost_vec ≤ c_max`), `Δecon = cost_vec[i, DEFER] ≤ c_max`. Thus `ΔE ≤ c_max - A = (1 - κ_A) c_max < 0`.
- **Case 3 (Some job group `G_i` has `m_i ≥ 2`):** Unset one selected variable `x_k ∈ G_i` **and simultaneously reset its backend's slack bits** `s'_j = argmin_{s_j} (u'_j + s_j - Q_j)^2` (`max(0, Q_j - u'_j)`). Here `Δecon = -cost_vec[k] ≤ 0`, `Δassign = A[(m_i - 2)^2 - (m_i - 1)^2] = -A(2m_i - 3) ≤ -A`, and `Δcap_j ≤ Φ_j(u_j - q_i) - Φ_j(u_j) ≤ 0`. Thus `ΔE ≤ -A < 0`.
- **Case 4 (Every group is one-hot `m_i = 1`, and some backend `j` has `u_j > Q_j`):** Move one job `i` assigned to `j` (`q_i ≥ 1`) to `DEFER` (`x_{ij} ← 0, x_{i,DEFER} ← 1`) **and simultaneously reset** `s'_j = max(0, Q_j - (u_j - q_i))`. Here `Δassign = 0`, by (2) (`0 ≤ cost_vec[i, j]` and `cost_vec[i, DEFER] ≤ c_max`) we have `Δecon = cost_vec[i, DEFER] - cost_vec[i, j] ≤ cost_vec[i, DEFER] ≤ c_max`, and `Δcap_j ≤ Φ_j(u_j - q_i) - cap_pen_j(u_j, s_j) ≤ Φ_j(u_j - q_i) - Φ_j(u_j) ≤ -B`. Thus `ΔE ≤ c_max - B = (1 - κ_B) c_max < 0`.

Since finite `{0, 1}^n` always attains a minimum and every non-feasible or non-consistent state has a strictly lower-energy state, under (1)–(6) every global minimizer lies in `consistent_mask ⊆ feasible_mask`, where all penalty terms vanish and `E(x, s) = Σ_k cost_vec[k] x_k`. ∎

#### 3. Why Single-Bit Local-Search Behaviour Fails at `κ = 2` (Why V2 §5.6 Excludes Slack Mode)
V2 §5.6's Penalty Lemma specifically relies on *single-variable changes* (`ΔE < 0`). In slack mode, flipping `x_{ij}: 1 → 0` **without simultaneously updating slack bits `s_{jb}`** alters the squared residual by:
```text
Δcap_j = B · [ q_i^2 - 2 q_i (u_j + s_j - Q_j) ].
```
When `u_j + s_j = Q_j` at an over-selected state (`m_i = 2`) with `κ_A = κ_B = 2` (`A = B = 2 c_max`):
```text
ΔE = -cost_{ij} - A + B q_i^2 = -cost_{ij} + 2 c_max (q_i^2 - 1).
```
- **Verified `q = 2` strict 1-flip infeasible local-minimum counterexample:** 1 job (`q = 2`), 2 backends (`Q_0 = Q_1 = 2`, `L_0 = L_1 = 2`, weights `1, 2`), shifted costs `[0, 0, 1]` (`c_max = 1.0`, `A = B = 2.0`), variables `[x_{b0}, x_{b1}, x_{DEFER}, s_{00}, s_{01}, s_{10}, s_{11}]`. At the infeasible state `x_trap = [1, 1, 0, 0, 0, 0, 0]` (`m = 2`, `u_0 = u_1 = 2`), `E(x_trap) = 2.0`, whereas **every Hamming-distance-1 neighbour has strictly higher energy**:
  - Flip `x_{b0}` or `x_{b1}` to `0`: `ΔE = -2.0 + B · 2^2 = +6.0 ⇒ E = 8.0`.
  - Flip `x_{DEFER}` to `1`: `ΔE = +1.0 + 3A - A = +7.0 ⇒ E = 9.0`.
  - Flip any slack bit (`w = 1` or `2`): `ΔE = +2.0` or `+8.0 ⇒ E = 4.0` or `10.0`.
  Meanwhile the true feasible global minimum `[1, 0, 0, 0, 0, 0, 1]` has `E = 0.0`.
- **Verified `q = 1` 1-flip infeasible plateau examples (V2 §7.2 default unit demand):** Even when `q_i = 1` and `cost = 0`:
  - *Over-selected plateau:* 1 job (`q = 1`), 2 backends (`Q_0 = Q_1 = 1`, `L_0 = L_1 = 1`), costs `[0, 0, 1]`, `A = B = 2.0`. Infeasible state `[1, 1, 0, 0, 0]` has `E = 2.0`, and all 5 single-bit neighbours have energies `[2.0, 2.0, 9.0, 4.0, 4.0] ≥ 2.0` (zero strictly decreasing 1-flip moves).
  - *Overloaded plateau:* 2 jobs (`q = [1, 1]`), 1 backend (`Q_0 = 1`, `L_0 = 1`), costs `[0, 1]` each, `A = B = 2.0`. Infeasible overloaded state `[1, 0, 1, 0, 0]` has `E = 2.0`, and all 5 single-bit neighbours have energies `[2.0, 5.0, 2.0, 5.0, 8.0] ≥ 2.0`.

#### 4. Explicit Counterexamples Where the Global-Optimum Guarantee Fails (Even at `κ = 2` or `κ ≤ 1`)
Because the theorem above is **conditional on assumptions (1)–(6)**, breaking any assumption invalidates global feasible-optimum preservation:
1. **`global_budget` active (`global_budget_mode = "decoder"`, assumption 6 violated):** `QuboBuilder` does not encode `global_budget`, so `check_allocation` / `feasible_mask` enforces `Σ client_cost ≤ global_budget` only externally. Take 1 job (`Q_0 = 1`, `allow_defer = True`, `κ = 2`) with `client_cost(b_0) = 10.0 > global_budget = 5.0` (while `client_cost(b_0) ≤ job.budget`), `raw_cost(b_0) = 0.2`, `defer_cost = 1.0`. After shifting (`[0.0, 0.8]`, `c_max = 1.0`, `A = 2.0`), the QUBO global minimum `[1, 0, 0]` (`b_0`, `E = 0.0`) violates `global_budget` (`feasible_mask == False`), whereas the best feasible allocation `[0, 1, 1]` (`DEFER`, `E = 0.8`) is strictly suboptimal in QUBO energy. *(Affects both pairwise and slack modes whenever `global_budget` binds.)*
2. **`allow_defer = False` (assumption 1 violated):** Without `DEFER`, fixing one capacity overflow can require displacing a chain of `k ≥ 3` jobs at total economic cost `k · c_max > B = 2 c_max` (or skipping a job at penalty `A = 2 c_max`).
   - **Verified 11-qubit counterexample (`κ_A = κ_B = 2.0`):** 4 jobs (`q = [1, 1, 1, 1]`), 4 backends (`Q = [1, 1, 1, 1]`, `L = [1, 1, 1, 1]`), `allow_defer = False`; job options & shifted costs: `j0: [b0(0.0), b1(1.0)]`, `j1: [b1(0.0), b2(1.0)]`, `j2: [b2(0.0), b3(1.0)]`, `j3: [b0(0.0)]`; `c_max = 1.0 ⇒ A = B = 2.0`. The **unique feasible allocation** `(b1, b2, b3, b0)` has cost `1 + 1 + 1 + 0 = 3.0`, whereas infeasible states (such as omitting `j0` or overloading `b0`) attain global QUBO minimum energy `2.0 < 3.0`.
3. **`κ ≤ 1` (assumption 5 violated):** If `κ_A ≤ 1` or `κ_B ≤ 1`, infeasible states tie or strictly beat feasible optima even when `allow_defer = True` and `global_budget = None` (e.g., an option with `cost_ij = 0` vs `cost_{i,DEFER} = c_max` at `κ_B = 1.0`).
4. **Non-integer demands / insufficient slack bits / unshifted negative costs (assumptions 2–4 violated):** Fractional `q_i` or `L_j < ceil(log2(Q_j + 1))` can leave nonzero `(u_j + s_j - Q_j)^2 > 0` on feasible allocations; unshifted negative costs allow economic savings exceeding `A` or `B`.

### A.5 QUBO-to-Ising Transformation and Equivalence (§5.7, §9.2)

Write `E(x) = Σ_k a_k x_k + Σ_{k < l} b_{kl} x_k x_l + c_0` (`a_k = Q[k, k]`, `b_{kl} = Q[k, l]`, `c_0 = offset`). Substituting `x_k = (1 - z_k) / 2` (`z_k = 1 - 2 x_k ∈ {+1, -1}`):
```text
E(z) = c_0 + Σ_k (a_k / 2)(1 - z_k) + Σ_{k < l} (b_{kl} / 4)(1 - z_k - z_l + z_k z_l)
     = [ c_0 + Σ_k a_k / 2 + Σ_{k < l} b_{kl} / 4 ]
       + Σ_k [ -a_k / 2 - (1/4) Σ_{l ≠ k} b_{kl} ] z_k
       + Σ_{k < l} (b_{kl} / 4) z_k z_l
```
Thus `H_P = Σ_k h_k Z_k + Σ_{k < l} J_{kl} Z_k Z_l + offset_ising · I` with:
- `h_k = -a_k / 2 - (1/4) Σ_{l ≠ k} b_{kl}`
- `J_{kl} = b_{kl} / 4` (`k < l`, strictly upper-triangular)
- `offset_ising = c_0 + Σ_k a_k / 2 + Σ_{k < l} b_{kl} / 4`
- `scale = max(1e-12, max(max|h|, max|J|))`

For every `b ∈ {0, 1}^n` (`z = 1 - 2x`), `E_Ising(z) = E_QUBO(x)` identically in `float64` arithmetic.

---

## B. Mandatory Golden Vectors (§9.3)

All four V2 §9.3 golden vectors (plus `c_max` edge cases and `(Q_j=5, q=[2,2,2])`) are locked in `tests/golden/r1_golden_vectors.json`:
- **G-A (assignment):** `cost = (0.0, 0.3, 0.9)`, `A = 1.8`, `offset = 1.8`; energies `(100)=0.0, (010)=0.3, (001)=0.9, (000)=1.8, (110)=2.1, (111)=8.4`.
- **G-B (pairwise capacity):** `cost = (0.0, 0.3, 0.0, 0.3)`, `A = B = 0.6`, `offset = 1.2`; minimum energy `0.3` attained by **two symmetric feasible assignments** `(1,0,0,1)` and `(0,1,1,0)`, with `(1,0,1,0)=0.6` and `(0,1,0,1)=0.6`.
- **G-C (Ising conversion):** `Q = [[1, 2], [0, -1]]`, `offset = 0.5` → `h = (-1.0, 0.0)`, `J_01 = 0.5`, `offset_ising = 1.0`, energies `(0.5, -0.5, 1.5, 2.5)`.
- **G-D (binary slack capacity):** `Q_j = 3`, 4 unit-demand jobs + DEFER + 2 slack bits (`n = 10`, `1024` states); `60` feasible states (`feasible_mask`), `15` consistent states (`consistent_mask`), `capacity_pairwise_is_exact == False`.

---

## C. Verification Status, Exploratory Evidence, and Planned Gate 3 Suite (§9.4, §20)

Every verification item below is explicitly separated by execution status:

### 1. Locally executed Phase 0–2 acceptance tests (33 tests reported passing in the implementation workflow on baseline `87e9e29`)
*(Executed by the local implementation workflow prior to R1 supplementary review; not independently executed by an external human reviewer.)*
- `make gate-0` (**7 passed**): Python 3.12.14 arm64, `pip check`, package imports, PennyLane `default.qubit`/`lightning.qubit`, SB3 PPO smoke, CP-SAT toy, `calibration.json` timing/RSS & lockfiles.
- `make gate-1` (**6 passed**): `Config` round-trip/validation, `statevector_bytes` / `memory_estimate_bytes` monotonicity & guard, `ObservableState` whitelist, seeding independence, manifest hashing, import-graph & no-global-RNG scan.
- `make gate-2` (**20 passed**): Trace hash/replay, paired exogenous invariance, scheduler determinism, job conservation, hand-computed §8.2 fidelity, OU drift/recalibration, outage blocking, chance-constraint σ-monotonicity, steady calibration targets (`util=0.6986`, `elig=0.9310`), capacity & accounting invariants, split leakage/locks, `ObservableState`/`FeedbackMask` separation, depth-100 reference circuit, expiry boundaries, multi-slot external backlog, dispatch rejection, 20-trace chance calibration, finite-shot fidelity variance.

### 2. Existing R1 mathematical reference tests (6 tests in `tests/test_r1_review_math.py`, `-m review`)
- `test_r1_golden_ga_assignment`, `test_r1_golden_gb_pairwise_and_two_symmetric_minimisers`, `test_r1_golden_gc_ising_equivalence`, `test_r1_golden_gd_exhaustive_qubo_assignment_capacity_slack`, `test_r1_cmax_zero_and_near_zero_penalty_rule`, `test_r1_pairwise_counterexample_q5_three_jobs_demand_2` (executed via standalone pure-Python reference arithmetic against `tests/golden/r1_golden_vectors.json`, **not** against Phase 3 production modules).

### 3. Exploratory pre-Phase-3 Python checks (non-gating, deterministic, standalone — NOT Gate 3 tests)
Executed directly on the mathematical QUBO equations via a standalone `.venv/bin/python` command while `src/qrapid/quantum/qubo.py` remains 0 bytes. **These checks are exploratory and non-gating; they do not modify or substitute for any formal Gate 3 acceptance criterion.**

**Exact reproducible command:**
```bash
.venv/bin/python -c '
import math, numpy as np

def eval_qubo_min(Q, q, opts, shifted, A, B, allow_defer):
    n_jobs, n_b = len(opts), len(Q)
    L = [math.ceil(math.log2(Qj + 1)) for Qj in Q]
    n_tot = sum(len(o) + (1 if allow_defer else 0) for o in opts) + sum(L)
    best_e, best_feas_e, best_states = float("inf"), float("inf"), []
    for b in range(1 << n_tot):
        bits = [(b >> (n_tot - 1 - k)) & 1 for k in range(n_tot)]
        idx, econ, assign_pen, used, one_hot = 0, 0.0, 0.0, [0] * n_b, True
        for i in range(n_jobs):
            g_len = len(opts[i]) + (1 if allow_defer else 0)
            gx = bits[idx:idx + g_len]
            idx += g_len
            if sum(gx) != 1:
                one_hot = False
            assign_pen += A * (1 - sum(gx)) ** 2
            for o_idx, val in enumerate(gx):
                econ += val * shifted[i][o_idx]
                if val == 1 and o_idx < len(opts[i]):
                    used[opts[i][o_idx]] += q[i]
        cap_ok = all(used[j] <= Q[j] for j in range(n_b))
        cap_pen = 0.0
        for j in range(n_b):
            s_val = sum((1 << bi) * bits[idx + bi] for bi in range(L[j]))
            idx += L[j]
            cap_pen += B * (used[j] + s_val - Q[j]) ** 2
        e = econ + assign_pen + cap_pen
        feas = one_hot and cap_ok
        if feas and econ < best_feas_e:
            best_feas_e = econ
        if e < best_e - 1e-12:
            best_e, best_states = e, [(feas, cap_pen == 0.0, econ, e)]
        elif abs(e - best_e) <= 1e-12:
            best_states.append((feas, cap_pen == 0.0, econ, e))
    return best_e, best_feas_e, best_states

def E_trap(bits):
    x0,x1,x2,s00,s01,s10,s11 = bits
    return 1.0*x2 + 2.0*(1-(x0+x1+x2))**2 + 2.0*(2*x0+s00+2*s01-2)**2 + 2.0*(2*x1+s10+2*s11-2)**2

x_trap = [1,1,0,0,0,0,0]
print("CE1 q=2 trap:", E_trap(x_trap), [E_trap([x_trap[i]^(1 if i==k else 0) for i in range(7)]) for k in range(7)],
      "gmin:", min(E_trap([(b>>(6-k))&1 for k in range(7)]) for b in range(128)))

def E_q1_m2(bits):
    x0,x1,x2,s0,s1 = bits
    return 1.0*x2 + 2.0*(1-(x0+x1+x2))**2 + 2.0*(x0+s0-1)**2 + 2.0*(x1+s1-1)**2

b1 = [1,1,0,0,0]
print("CE2a q=1 m=2 plateau:", E_q1_m2(b1), [E_q1_m2([b1[i]^(1 if i==k else 0) for i in range(5)]) for k in range(5)])

def E_q1_ov(bits):
    x00,x0d,x10,x1d,s0 = bits
    return 1.0*x0d + 1.0*x1d + 2.0*(1-(x00+x0d))**2 + 2.0*(1-(x10+x1d))**2 + 2.0*(x00+x10+s0-1)**2

b2 = [1,0,1,0,0]
print("CE2b q=1 ov plateau:", E_q1_ov(b2), [E_q1_ov([b2[i]^(1 if i==k else 0) for i in range(5)]) for i in range(5)])

be_nd, bf_nd, bs_nd = eval_qubo_min([1,1,1,1], [1,1,1,1], [[0,1],[1,2],[2,3],[0]], [[0.0,1.0],[0.0,1.0],[0.0,1.0],[0.0]], 2.0, 2.0, False)
print("CE3 allow_defer=False:", "best_feas=", bf_nd, "global_min_E=", be_nd, "states_sample=", bs_nd[:2])

for allow_defer, kappa in [(True, 2.0), (True, 1.5), (True, 1.0), (False, 2.0)]:
    rng = np.random.default_rng(123)
    evaluated, feasible_found, failures = 0, 0, 0
    for _ in range(500):
        n_jobs, n_b = int(rng.integers(2, 4)), int(rng.integers(1, 3))
        Q = [int(rng.integers(1, 4)) for _ in range(n_b)]
        q = [int(rng.integers(1, 3)) for _ in range(n_jobs)]
        opts, raw_costs = [], []
        for _i in range(n_jobs):
            mask = rng.random(n_b) < 0.85
            if not mask.any():
                mask[int(rng.integers(0, n_b))] = True
            jo = [j for j in range(n_b) if mask[j]]
            opts.append(jo)
            rc = list(rng.uniform(0.0, 2.0, size=len(jo)))
            if allow_defer:
                rc.append(float(rng.uniform(1.0, 2.0)))
            raw_costs.append(rc)
        shifted = [[c - min(rc) for c in rc] for rc in raw_costs]
        flat = [c for sc in shifted for c in sc]
        c_max = max(flat) if flat else 0.0
        if c_max < 1e-6:
            c_max = 1.0
        n_tot = sum(len(o) + (1 if allow_defer else 0) for o in opts) + sum(math.ceil(math.log2(Qj + 1)) for Qj in Q)
        if n_tot > 13:
            continue
        evaluated += 1
        _, bf, bs = eval_qubo_min(Q, q, opts, shifted, kappa * c_max, kappa * c_max, allow_defer)
        if bf < float("inf"):
            feasible_found += 1
            if any((not st[0]) or abs(st[2] - bf) > 1e-9 for st in bs):
                failures += 1
    print(f"SWEEP allow_defer={allow_defer} kappa={kappa}: evaluated={evaluated} feasible_found={feasible_found} failures={failures}")
'
```

**Parameters and exact expected output:**
- *Fixed seed & instance rules:* Independent `np.random.default_rng(123)` (`PCG64`) per sweep (`500` draws each); `n_jobs ∈ {2, 3}`, `n_b ∈ {1, 2}`, `Q_j ∈ {1, 2, 3}`, `q_i ∈ {1, 2}`, option probability `0.85` (forcing `≥ 1` option), `raw_opt ~ U(0, 2)`, `defer ~ U(1, 2)` when `allow_defer=True`, `global_budget = None`, max `13` qubits, per-job shift + §9.1 `c_max`, `A = B = κ · c_max`. Feasible iff one-hot (`sum(gx) == 1`) and `used_j <= Q_j ∀j`; failure iff feasible exists and any global minimizer (`E <= best_E + 1e-12`) is infeasible or `abs(econ - best_feas_e) > 1e-9`.
- *Expected output (observed verbatim):*
  ```text
  CE1 q=2 trap: 2.0 [8.0, 8.0, 9.0, 4.0, 10.0, 4.0, 10.0] gmin: 0.0
  CE2a q=1 m=2 plateau: 2.0 [2.0, 2.0, 9.0, 4.0, 4.0]
  CE2b q=1 ov plateau: 2.0 [2.0, 5.0, 2.0, 5.0, 8.0]
  CE3 allow_defer=False: best_feas= 3.0 global_min_E= 2.0 states_sample= [(False, True, 0.0, 2.0), (False, True, 0.0, 2.0)]
  SWEEP allow_defer=True kappa=2.0: evaluated=500 feasible_found=500 failures=0
  SWEEP allow_defer=True kappa=1.5: evaluated=500 feasible_found=500 failures=0
  SWEEP allow_defer=True kappa=1.0: evaluated=500 feasible_found=500 failures=44
  SWEEP allow_defer=False kappa=2.0: evaluated=500 feasible_found=186 failures=0
  ```
  *(Note: with `allow_defer=False` on 2–3 jobs, 314/500 draws had no feasible allocation and none triggered a ≥ 3-job chain, explaining why targeted structural chain counterexamples like `CE3` are required alongside random sweeps in Gate 3.)*

### 4. Planned for Phase 3 implementation (to be authored in `tests/test_phase3_allocation_qubo_ising.py`, NOT yet written or run)
- Production unit tests calling `allocation/{costs,eligibility,feasibility,model}.py` and `quantum/{qubo,ising}.py`:
  - `raw_cost_matrix` tests: signed `P̂ < 0` increases cost vs `P̂ = 0`; no `V̂` proxy; `defer_cost >= 1.0`; `E_ref` explicit float override, `calibration.json` load, and `ContractError` on missing/`None`/bool/zero/negative/`NaN`/`±inf` `E_ref`.
  - `eligible_options` tests: §7.4 hard checks, §5.2 chance constraints, sorting by `raw_cost`, pruning to `MAX_ELIGIBLE_PER_JOB = 3`.
  - Production `QuboBuilder` & `qubo_to_ising` verification on G-A..G-D (tolerance `< 1e-12`).
  - Explicit production-builder tests for all Section A.4 counterexamples: `q = 2` 1-flip trap, `q = 1` plateaus, `allow_defer = False` 11-qubit global failure at `κ = 2.0`, and `global_budget`-binding global failure at `κ = 2.0`.

### 5. Planned for Gate 3 (to be executed via `make gate-3` after Phase 3 implementation, NOT yet run)
- `test_qubo_coefficients_match_reference`: 200 randomized `AllocationInstance`s vs an independent pure-Python reference loop (`max|Q - Q_ref| < 1e-12`, `|offset - offset_ref| < 1e-12`).
- Exhaustive one-hot penalty check over all `2^n` states of 200 random tiny instances.
- Pairwise capacity check (`B · #conflicting_pairs`) + `capacity_pairwise_is_exact` vs independent subset brute force across 500 random capacity configurations.
- Exhaustive binary slack representation check on G-D + random `Q_j ∈ {1..7}`.
- Decoder equivalence (`QuboProblem.decode(bits)` vs `check_allocation`, `feasible_mask`, `consistent_mask`) across all `2^n` states of 200 instances.
- 500 randomized tiny-instance (`n ≤ 12`) optimality comparisons: `brute_force_oracle(qp)` vs an independent test-local OR-Tools `cp_model` solver (`|obj_bf - obj_cpsat| < 1e-9`), keeping `src/qrapid/solvers/cpsat.py` untouched until Phase 4.
- Deterministic penalty-rule & slack-mode sweeps (500 seeded instances per mode, `n ≤ 12`, across `κ ∈ {1.0, 1.5, 2.0, 4.0, 8.0}`, comparing pairwise vs slack, recording 1-flip/2-flip infeasible local-minimum & plateau rates, slack consistency fraction, and `tune_penalties` trigger rates/failures up to `kappa_max = 16.0` in `docs/FINDINGS.md`).
- Exhaustive Ising/QUBO equivalence across all `2^n` states of 200 random instances (`n ≤ 12`, `< 1e-9`) plus `pauli_terms` verification and negative tests detecting inverted bit order (LSB-first) and inverted spin convention (`x = (1 + Z)/2`).
- Window property test: 1,000 random queues verifying `qubit_count(window) ≤ cap` **including slack bits**.

---

## D. Interface Consistency Report (§14.1, §14.3, §14.4, §14.6)

| Component / Module | V2 Contract & Shape / Dtype | Reconciliation & Notes |
|---|---|---|
| **Allocation objective & cost normalisation** (`allocation/costs.py`) | `raw_cost_matrix(options_by_job, weights, now, defer_inputs) -> tuple[list[list[float]], list[float]]` | Uses §5.3 formula (`α·Ĉ + β·L̂ + γ·Ê + δ·Q̂ + ε·p_viol − η·P̂ − ζ·Û`); `defer_inputs` supplies `jobs`, `slots_by_backend`, optional `E_ref` override, and optional `calibration_path` (validated strictly numeric, non-bool, finite, `> 0`, raising `ContractError` on invalid/missing `E_ref`). |
| **Eligibility & option pruning** (`allocation/eligibility.py`) | `eligible_options(job, backends, now, opt_latency_s, weights, chance) -> list[OptionEstimate]` | Delegates §7.4 hard checks & §5.2 chance constraints to Phase 2's `estimate_option_from_state`, computes `raw_cost`, sorts ascending, and keeps `≤ MAX_ELIGIBLE_PER_JOB = 3`. |
| **Pairwise vs slack encoding** (`allocation/feasibility.py`) | `capacity_pairwise_is_exact(options_by_job, capacity, demand) -> bool`; `plan_capacity_encoding(...) -> dict[int, Literal["none","pairwise","slack"]]`; `qubit_count(...) -> int` | Enumerates subsets per local backend (`≤ 2^4 = 16` subsets for `N_w ≤ 4`); counts `sum_i(|E_i| + allow_defer) + sum_{j: "slack"} ceil(log2(capacity[j] + 1))`. |
| **Qubit-cap enforcement** (`allocation/model.py`, `quantum/qubo.py`) | `build_instance(..., qubit_cap, ...)` → `(AllocationInstance | None, list[Job])`; `QuboBuilder(penalty_cfg, qubit_cap).build(inst)` | `build_instance` recomputes full `qubit_count` (incl. slack) per tentative window; `QuboBuilder.build` enforces `n ≤ qubit_cap` and raises `QubitBudgetExceeded(n, cap)` if exceeded. |
| **QUBO variable ordering & decoding** (`quantum/qubo.py`) | `VarRef`, `QuboProblem` (`Q: (n,n) float64` upper-tri, `cost_vec: (n,) float64`, `bits_matrix(n): (2^n, n) uint8`), `decode(bits) -> Allocation` | Contiguous per-job `x` variables (options + DEFER) in window order, followed by slack bits by backend index then bit `b`; MSB-first ordering `(b >> (n-1-k)) & 1`; `decode` sets `feasible` via `check_allocation`. |
| **Ising convention & equivalence** (`quantum/ising.py`) | `IsingProblem` (`h: (n,) float64`, `J: (n,n) float64` strictly upper-tri, `offset: float`, `scale >= 1e-12`), `qubo_to_ising`, `ising_energies`, `pauli_terms` | Exact `x = (1 - Z)/2` (`z = 1 - 2x`); `ising_energies(qubo_to_ising(qp)) == qp.energies()`; `pauli_terms` returns `(coeffs, wires)` for Hamiltonian export. |
| **Oracle-only evaluation & leakage prevention** (`quantum/qubo.py`, `core/config.py`) | `tune_penalties` (offline-only), `brute_force_oracle` (eval/test-only), `PenaltyConfig.tune: bool = False` | `QuboBuilder.build` never invokes `tune_penalties` or `brute_force_oracle`; `ObservableState` and `AllocationInstance` never carry oracle optima or exact `e_min`. |

**Repository conflicts:** None. Phase 4 `src/qrapid/solvers/cpsat.py` stays 0 bytes during Phase 3.

---

## E. Computational Feasibility & Impact on Quantum Optimization (§5.8, §5.9)

### 1. Memory and Gate 3 Runtime (MacBook Air M2, 16 GB RAM, CPU-only)
- **Maximum allocation variables & qubits:** Window `N_w ≤ 4`, `MAX_ELIGIBLE_PER_JOB = 3`, `allow_defer = True` yields `≤ 16` raw assignment variables before capping; `build_instance` enforces `n = n_x + n_slack ≤ QUBIT_CAP_HARD = 14` (`12` for training).
- **Statevector & enumeration memory at `n = 14` (`2^14 = 16,384` states):**
  - `bits_matrix(14)`: `(16384, 14) uint8` = `224 KiB`
  - `energies()` / `objective_vector()`: `(16384,) float64` = `128 KiB` each
  - `feasible_mask()` / `consistent_mask()`: `(16384,) bool` = `16 KiB` each
  - `M(14) = 256 KiB`, `memory_estimate_bytes(14, 24, "numpy") = 1.34 MiB` ≪ `MEM_CEILING_MB = 512 MiB`.
- **Planned Gate 3 runtime:** `< 10 s` total on CPU (200 × `2^12` NumPy checks `< 0.5 s`, 500 CP-SAT + brute-force checks `~1–3 s`, 1,000 window checks `< 1 s`).

### 2. Scientific Validity: Why Global Optimality Does Not Guarantee Quantum/Local Optimizer Convergence
1. **Non-convex continuous parameter landscape vs. discrete global minimum:** Even when assumptions (1)–(6) guarantee that the *discrete bitstring* minimizing `E(x, s)` is feasible and optimal, Phase 5 VQE and QAOA minimize `E(θ) = ⟨ψ(θ) | H_P | ψ(θ)⟩` over a depth- and gate-bounded variational family (`K_MAX_GATES = 24`, budgets `max_evals ∈ {60, 150, 300}`) using derivative-free/noisy local optimizers (COBYLA, Adam, SPSA). Expressibility limits, finite evaluation budgets, barren-like flat directions, and shot noise prevent guaranteed convergence to the ground-state bitstring.
2. **Impact of slack-mode infeasible local minima, plateaus, and slack-bit dilution:**
   - As proved in Section A.4, in slack mode at `κ = 2` every feasible assignment corresponds to only `1` out of `2^{Σ L_j}` slack combinations (`consistent_mask` is exponentially sparser than `feasible_mask`, e.g., `15/60` in G-D). Any parameterized state initialized on feasible `x` with uniform slack bits (such as `hadamard` or `onehot_w` in Phase 5) places `1 - 2^{-Σ L_j}` of its weight on **slack-inconsistent** states carrying capacity penalties `≥ B`.
   - Furthermore, strict 1-flip infeasible local minima (`q ≥ 2`) and 1-flip infeasible plateaus (`q = 1`) act as spurious traps for classical bit-flip local search and low-depth QAOA/VQE mixers that fail to correlate assignment flips with exact binary slack updates, degrading both `p_alloc_feas` and `p_qubo_consistent` (reported separately in Phase 5 per V2 §5.8).
   - Raising penalties via `tune_penalties` (up to `κ_max = 16.0`) cannot remove `global_budget` decoder rejections and widens the spectral range `(e_ub - e_lb)`, hardening optimization conditioning.
3. **Disclosure in living project logs:** All `E_ref` calibration scope constraints, conditional vs. non-universal slack guarantees, 1-flip traps/plateaus, and quantum optimization implications are recorded in `docs/FINDINGS.md` and `docs/THREATS_TO_VALIDITY.md`.

---

## F. Final R1 Review Checklist

- **Remaining mathematical uncertainties:**
  1. Conditional slack-mode global optimality holds only under assumptions (1)–(6) (and breaks under `allow_defer=False`, active `global_budget`, or `κ ≤ 1`); Gate 3 quantifies empirical behaviour and infeasible trap rates across deterministic 500-instance sweeps.
  2. `global_budget_mode = "decoder"` keeps global budget out of QUBO encoding (`kappa_C` reserved), meaning QUBO energy alone does not enforce global-budget constraints (`check_allocation` / `feasible_mask` filters them at decoding).
- **Unresolved modelling decisions:**
  1. Confirm `E_ref` policy: read validated positive finite non-bool `defer_inputs["E_ref"]` when provided, else load `simulator_calibration.E_ref` from `calibration.json`, raising `ContractError` on invalid/missing `E_ref` (never hardcode `58.5049`; freeze `train` `E_ref` across evaluation splits).
  2. Confirm creating `git tag -a gate-2-approved 87e9e29ab7405d068c6590d1cb630b9b550f2a1c` while leaving `gate-2-green` untouched at `6d57a1dc369ba2c57b83a34a658fa83bad9a292d`.
- **Expected CPU & memory costs:** `< 10 s` Gate 3 CPU runtime; `1.34 MiB` working-set estimate at `n = 14` (within `512 MiB` ceiling and 16 GB RAM).
- **Independent test strategy:** Naive Python-loop reference QUBO builder (200 instances), exhaustive bit-level checks (one-hot, decoder, slack, Ising), independent test-local OR-Tools CP-SAT reference (500 instances), bit-order & spin-sign negative tests, `κ ≤ 1` negative control, `global_budget` & `allow_defer=False` & `q ∈ {1,2}` 1-flip trap tests, 1,000-queue window cap tests.
- **Exact files to be changed in Phase 3 (only after `PROCEED`):**
  - `src/qrapid/allocation/{__init__,costs,eligibility,feasibility,model}.py`
  - `src/qrapid/quantum/{__init__,qubo,ising}.py`
  - `tests/test_phase3_allocation_qubo_ising.py`
  - `docs/FINDINGS.md`, `docs/THREATS_TO_VALIDITY.md`
- **Exact Gate 3 acceptance criteria (§20):** All tests in `make gate-3` pass with 0 skipped/relaxed assertions; golden vectors G-A..G-D pass `< 1e-12`; reference QUBO equality `< 1e-12` (200 instances); brute-force == CP-SAT `< 1e-9` (500 instances); pairwise Lemma passes `κ ∈ {1.5, 2, 4, 8}` and fails control `κ ≤ 1`; Ising equivalence `< 1e-9` (200 instances) + spin-sign negative test fails; window `qubit_count ≤ cap` including slack bits (1,000 queues); slack-mode empirical results logged to `docs/FINDINGS.md`; Phase 4+ modules remain 0 bytes.

Decision: PROCEED
Reviewer: Human-approved by repository owner (see docs/reviews/R1_SUPPLEMENTARY_HUMAN_SIGNOFF.md; subject to three safeguards)
Date: 2026-12-16
