# R2 Design Review — Phase 5: Quantum Simulation, VQE, and QAOA

- **Project:** Q-RAPID / RAQO
- **Phase:** 5 (Quantum Simulation, Resource Accounting, VQE, QAOA, Sampling, Decoding, and Track-A Harness)
- **Authoritative Spec:** `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` (§§5.8–5.9, §6.4, §8.3, §9.2–9.4, §10.3, §14.6–14.8, §16.2, §17.4, §18, §19.1–19.2, §20 Gate 5)
- **Verified Repository Baseline:**
  - Branch `main` (`HEAD == origin/main`): `db6eca93927c80693d957e92ff637a42b4ab4282` (`docs: record human Gate 4 approval for 6464adf`)
  - Approved Phase 4 implementation (`gate-4-green`): `6464adf963989ddd719503a3ef77adcf21369be4`
  - Preserved immutable tags: `gate-0-green`, `gate-1-green`, `gate-2-green`, `gate-2-approved`, `gate-3-green`, `gate-4-green`
  - Verified Phase 5–12 stubs: all `0` bytes (`quantum/{ansatz,decoder,engines,qaoa,resources,sampling,vqe}.py`, `envs/{circuit_env,instance_factory,qaas_env}.py`, `agents/{__init__,circuit_controller,ddqn,features,ppo_train,rewards}.py` [note: Phase 1 `agents/observable.py` is already implemented], `raqo/orchestrator.py`, `surrogate/*`, `api/*`, `extensions/*`, `tracking/*`)
- **Date:** 2026-12-16
- **Reviewer:** Project owner + Independent R2 Audits (Rounds 1–6)
- **Decision:** PROCEED

---

## 1. Scope and Non-Goals

### In-Scope (Phase 5 Only)
1. **Circuit & ansatz contracts (`src/qrapid/quantum/ansatz.py`):** `GateKind`, `InitKind`, `GateOp`, `AnsatzSpec`, `initial_state` (`zero`, `hadamard`, `onehot_w`), `fixed_hea`, `device_edges`, and `OptimizerDeviceSpec`.
2. **Statevector & noise simulation engines (`src/qrapid/quantum/engines.py`):** `Engine` protocol, `FastSimEngine` (NumPy tensordot reference-speed engine), `PennyLaneEngine` (`default.qubit`/`lightning.qubit` parity + PyTorch backprop gradient path), `NoisyEngineWrapper` (Level-1 global depolarising + readout flip channel), and `DensityMatrixReference` (Level-2 per-gate depolarising channel validation for `n <= 8`).
3. **Resource & gate accounting (`src/qrapid/quantum/resources.py`):** `initial_state_counts`, `circuit_counts`, `qaoa_gate_counts`, and deterministic Policy A router `route_sequence` (reporting separate preparation counts, body/layer counts, and exact non-overlapping totals under dynamic logical-to-physical mapping `pi`), plus statevector/peak-memory checks delegating to `qrapid.core.constants`.
4. **Variational & QAOA solvers (`src/qrapid/quantum/vqe.py`, `src/qrapid/quantum/qaoa.py`):** `VQEConfig`, `VQEResult`, dedicated `QAOAResult` structural peer (`D1`, §5 / §14), `run_vqe` (COBYLA, Adam, SPSA; `ideal` and `shot` objective modes), and `run_qaoa` (`x` and optional `xy` mixers).
5. **Candidate sampling & allocation decoding (`src/qrapid/quantum/sampling.py`, `src/qrapid/quantum/decoder.py`):** Finite-shot multinomial sampling (`shots_final`), duplicate aggregation, `Candidate`, `rank_candidates`, `best_feasible`, and `decode_bits` delegating strictly to Phase 3 `check_allocation` / `QuboProblem.decode`.
6. **Quantum-route integration in `solve_round` (`src/qrapid/solvers/fallback.py`):** Complete steps 3–10 of §10.3 for `route="quantum_first"` using fixed HEA (`fixed_hea` / `fixed_hea_onehot`, no DDQN/PPO dependency), triggering `VQE_TIMEOUT`, `VQE_EXCEPTION`, `NO_FEASIBLE_CANDIDATE`, `QUALITY_GUARD`, and `QUBIT_CAP` cleanly without breaking any classical Gate 4 behavior.
7. **Track-A static instance factory & solver benchmark harness (`src/qrapid/envs/instance_factory.py`, `experiments/track_a_solver_benchmark.py`):** Deterministic `A1_tiny`..`A5_tight` generator with disjoint split seeds and matched-budget Track-A runner for the 14 fixed classical/quantum comparators (`§9`), emitting `SolverMetrics`.

### Strict Non-Goals (Out of Scope Until Phases 6–12)
- No DDQN (`agents/ddqn.py`, `agents/circuit_controller.py`, `envs/circuit_env.py`, `agents/features.py`, `agents/rewards.py`) — Phase 6.
- No Surrogate or PPO (`surrogate/*`, `envs/qaas_env.py`, `agents/ppo_train.py`) — Phase 7.
- No full `RAQOOrchestrator` / S3–S7 closed loop (`raqo/orchestrator.py`) — Phase 8.
- No API/Dashboard/MLflow (`api/*`, `tracking/*`) — Phase 9.
- No Extensions E1–E3 (`CRY` gate execution, GATv2, Pareto/Nash bargaining) — Phase 11 (`>= M2` only).
- No changes to `requirements*.txt` (`numpy==2.5.5`, `pennylane==0.45.1`, `pennylane-lightning==0.45.0`, `torch==2.15.0`, `scipy==1.18.1` already verified in `docs/ENV_REPORT.md`).

---

## 2. Current Production API Compatibility Assessment

Direct inspection of Phase 1–4 production modules confirms exact interfaces Phase 5 builds upon:

| Module | Verified Production Contract | Phase 5 Integration / Constraint |
|---|---|---|
| `src/qrapid/core/constants.py` | `QUBIT_CAP_HARD = 14`, `QUBIT_CAP_TRAIN = 12`, `K_MAX_GATES = 24`, `MEM_CEILING_MB = 512`, `SHOTS_FINAL = 1024`, `SHOTS_STATE = 256`, `statevector_bytes(n)`, `memory_estimate_bytes(n, n_gates, mode)`, `assert_memory_ok(n, n_gates, mode, ceiling_mb)`. | Engines and `resources.py` MUST enforce `QUBIT_CAP_HARD` and `assert_memory_ok` directly; never reimplement or lift caps. |
| `src/qrapid/core/errors.py` | `QubitBudgetExceeded(n, cap, message=None)`, `InfeasibleInstance`, `ContractError`. | Shape/dtype/norm/wire/parameter/optimizer-mode violations raise `ContractError`; `n > QUBIT_CAP_HARD` or `est_mb > MEM_CEILING_MB` raises `QubitBudgetExceeded`. |
| `src/qrapid/core/config.py` & `configs/solver_budgets.yaml` | `BudgetLevel(max_evals, max_gates, shots_final, time_limit_s)` for levels `0, 1, 2`; `Config.opt_device_timing = {"shots_per_eval": 1024, "t_shot_s": 0.0005, "t_overhead_s": 0.3}`. | `max_evals` counts ALL probability/gradient evaluations; modelled VQE latency uses `n_evals * (shots_per_eval * t_shot_s + t_overhead_s)`. |
| `src/qrapid/quantum/qubo.py` | `QuboProblem` (`n`, `Q`, `offset`, `var_index`, `job_groups`, `cost_vec`, `cost_offset`, `c_max`, `penalties`, `e_lb`, `e_ub`, `instance`), `energies()`, `feasible_mask()`, `consistent_mask()`, `decode(bits)`, `objective_vector()`, `bits_matrix(n)` (MSB-first `uint8`). | `onehot_w` uses `qp.job_groups` and `qp.var_index`; `decoder.decode_bits` delegates to `qp.decode`; VQE evaluates `p @ qp.energies()`; `e_lb`/`e_ub` feed normalized energy. |
| `src/qrapid/quantum/ising.py` | `IsingProblem(n, h, J, offset, scale)`, `qubo_to_ising(qp)`, `ising_energies(ip)`, `pauli_terms(ip)`. | `IsingProblem` omits `job_groups`, so `qaoa.py` and `resources.qaoa_gate_counts` take `qp` or `job_groups` when `mixer="xy"` (`D4`). |
| `src/qrapid/allocation/feasibility.py` | `check_allocation(inst, assign)`, `feasible_mask_bits(inst, var_index, n)`. | Canonical feasibility oracle; never infer feasibility from QUBO energy. |
| `src/qrapid/envs/noise.py` | `topology_edge_count(topology, n_qubits)` (`all_to_all`, `line`, `ring`, `grid`, `heavy_hex_like`). | *Discrepancy flagged (`D3`):* `noise.py:62-67` (`line 65`) uses `range(0, n-4, 4)` bridges giving node `4` degree `4` (`> 3`), whereas §14.7 specifies `"heavy_hex_like": degree<=3`. Documented reconciliation in §4 & §14. |
| `src/qrapid/solvers/fallback.py` | `solve_round(inst, route, budget_level, cfg, controller, rng, *, quality_guard_tau=None, benchmark_oracle=False, mode="real", surrogate=None, prev_telemetry=None)` raises `NotImplementedError` for `route="quantum_first"` when `n <= cfg.qubit_cap_hard`. | Phase 5 wires steps 3–10 for fixed controllers (`controller=None` defaults to `fixed_hea` / explicit `ControllerProtocol` when `ddqn` unavailable) without modifying classical behavior. |
| `src/qrapid/metrics/collectors.py` | `SolverMetrics` (`18` fields + `extra`, `19` total), `EpisodeMetrics` (`35` + `10` fields). | Track-A harness emits all `18` `SolverMetrics` fields cleanly matching §14.12 & §16.2. |

---

## 3. Mathematical Derivations and Independently Verified Examples

### A. QUBO-to-Ising Mapping ($x = (1 - Z)/2$)

For binary $x_k \in \{0, 1\}$ and Pauli eigenvalue $z_k = 1 - 2x_k \in \{+1, -1\}$, substitute $x_k = (1 - z_k)/2$ into an upper-triangular QUBO $E(x) = c_0 + \sum_{k=0}^{n-1} Q_{kk} x_k + \sum_{k < l} b_{kl} x_k x_l$ (with $b_{kl} = Q_{kl}$ for $k < l$, $b_{kl} = Q_{lk}$ for $k > l$):
- Diagonal terms: $Q_{kk} \frac{1 - z_k}{2} = \frac{Q_{kk}}{2} - \frac{Q_{kk}}{2} z_k$.
- Off-diagonal terms ($k < l$): $b_{kl} \frac{1 - z_k}{2}\frac{1 - z_l}{2} = \frac{b_{kl}}{4}(1 - z_k - z_l + z_k z_l)$.

Collecting constant, linear $Z_k$, and quadratic $Z_k Z_l$ ($k < l$) coefficients gives identically:
$$h_k = -\frac{Q_{kk}}{2} - \frac{1}{4}\sum_{l \ne k} b_{kl}, \qquad J_{kl} = \frac{b_{kl}}{4}\;(k < l), \qquad \text{offset}_{\text{Ising}} = c_0 + \frac{1}{2}\sum_{k=0}^{n-1} Q_{kk} + \frac{1}{4}\sum_{k < l} b_{kl}$$

**Independent R1 Golden Vector `G-C` Check (`tests/golden/r1_golden_vectors.json`):**
Given $Q = \begin{pmatrix} 1 & 2 \\ 0 & -1 \end{pmatrix}$, $c_0 = 0.5$:
- $h_0 = -1/2 - 2/4 = -1.0$, $h_1 = -(-1)/2 - 2/4 = 0.0 \implies h = (-1.0, 0.0)$
- $J_{01} = 2/4 = 0.5$
- $\text{offset}_{\text{Ising}} = 0.5 + (1 - 1)/2 + 2/4 = 1.0$
- Bitstring energies (MSB-first `00, 01, 10, 11` $\leftrightarrow z \in \{(+1,+1), (+1,-1), (-1,+1), (-1,-1)\}$):
  - `00`: $1.0 + (-1)(+1) + 0 + 0.5(+1)(+1) = 0.5$
  - `01`: $1.0 + (-1)(+1) + 0 + 0.5(+1)(-1) = -0.5$
  - `10`: $1.0 + (-1)(-1) + 0 + 0.5(-1)(+1) = 1.5$
  - `11`: $1.0 + (-1)(-1) + 0 + 0.5(-1)(-1) = 2.5$
  Matches production `QuboProblem.energies()` and `ising_energies()` with `max_diff = 0.0`.

### B. Statevector Simulation & MSB-First Gate Conventions

Under MSB-first ordering (`bits_matrix(n)` row $b$ satisfies $x_k = (b \gg (n - 1 - k)) \,\&\, 1$), reshaping statevector $\psi \in \mathbb{C}^{2^n}$ (`complex128`) as $\Psi \in \mathbb{C}^{2 \times 2 \times \dots \times 2}$ aligns axis $k$ directly with wire/variable $k \in \{0, \dots, n-1\}$.

- **Single-qubit unitaries ($c = \cos(\theta/2), s = \sin(\theta/2)$):**
  $$R_X(\theta) = \begin{pmatrix} c & -is \\ -is & c \end{pmatrix}, \quad R_Y(\theta) = \begin{pmatrix} c & -s \\ s & c \end{pmatrix}, \quad R_Z(\theta) = \begin{pmatrix} e^{-i\theta/2} & 0 \\ 0 & e^{i\theta/2} \end{pmatrix}$$
  Unitarity ($U^\dagger U = I_2$, $\det U = 1$) guarantees $\|\Psi'\|_2 = \|\Psi\|_2$. Tensor action on axis $k$: `np.moveaxis(np.tensordot(U, psi_t, axes=([1], [k])), 0, k)` updates amplitude slice $|x_k\rangle \mapsto \sum_{x'_k} U_{x'_k, x_k} |x'_k\rangle$ leaving all other wires invariant.
- **Two-qubit gates on wires `(ctrl, tgt)` (`ctrl != tgt`, both in `0..n-1`):**
  - `CZ(a, b)`: phase-flips slices where `axis[a] == 1` AND `axis[b] == 1` by `-1.0`. Symmetric in `(a, b)`, unitary, diagonal.
  - `CNOT(ctrl, tgt)`: swaps slice `(axis[ctrl] == 1, axis[tgt] == 0)` with `(axis[ctrl] == 1, axis[tgt] == 1)`, leaving `(axis[ctrl] == 0)` unchanged: $|1, 0\rangle \leftrightarrow |1, 1\rangle$, $|0, y\rangle \mapsto |0, y\rangle$. Unitary involution.
- **Numerical & validation invariants:**
  - Strict `dtype=np.complex128` for statevectors, `dtype=np.float64` for probability vectors `probs = |psi|^2` (`|sum(probs) - 1.0| < 1e-12`).
  - Independent test against PennyLane `default.qubit` (`n=4` mixed `RX/RY/RZ/CNOT/CZ`) achieved `max_abs_diff = 1.388e-16` and `norm_err = 0.0`.
  - Edge cases: `n == 0` -> `QubitBudgetExceeded` or `ContractError` (raise `ContractError` for `n < 1` in `FastSimEngine`/`PennyLaneEngine`, since QUBO/Ising allocation engines require `n >= 1`); out-of-range wires (`< 0` or `>= n`), self-edges (`a == b`), invalid `GateKind`, `param_idx` out of range (`>= len(theta)` or `< 0`), non-finite `theta`/`init_state`, or unnormalized `init_state` (`|norm - 1| > 1e-10`) MUST raise `ContractError`.

### C. Initial State Preparation (`zero`, `hadamard`, `onehot_w`)

1. **`zero`:** $|\psi_0\rangle = |0\rangle^{\otimes n}$, $\psi_0[0] = 1 + 0j$, others $0$. Implemented preparation circuit: empty gate sequence `()`. Exact counts: `init_n_1q = 0`, `init_ideal_n_2q = 0`, `init_routing_swaps = 0`, `init_n_2q = 0`, `init_depth = 0`.
2. **`hadamard` (used by VQE `hadamard` & QAOA `mixer="x"`):** $|\psi_+\rangle = |+\rangle^{\otimes n} = 2^{-n/2} \sum_{b=0}^{2^n-1} |b\rangle$. Implemented preparation circuit: one parallel Hadamard gate per qubit `[H(0), ..., H(n - 1)]`. Exact counts: `init_n_1q = n`, `init_ideal_n_2q = 0`, `init_routing_swaps = 0`, `init_n_2q = 0`, `init_depth = 1`.
3. **`onehot_w` (used by VQE `onehot_w` & QAOA `mixer="xy"`):** Given disjoint job groups $G_0, \dots, G_{N_w-1}$ of sizes $m_i = |G_i| \ge 1$ (`qp.job_groups`, $G_i = (q_0, \dots, q_{m_i - 1})$) and slack qubits `S` (`var_index[k].kind == "slack"` remaining in $|0\rangle$):
   $$|\psi_W\rangle = \left(\bigotimes_{i=0}^{N_w - 1} \frac{1}{\sqrt{m_i}} \sum_{k \in G_i} |e_k^{(G_i)}\rangle\right) \otimes |0\rangle^{\otimes |S|}$$
   - **Exact implemented primitive `{RY, CNOT}` preparation circuit (`onehot_prep_ops`):**
     For each job group $G_i = (q_0, \dots, q_{m_i - 1})$ independently (no Phase 5 `"CRY"` gate needed):
     - If $m_i = 1$: `RY(pi)` on $q_0$ (`1` 1Q gate, `0` CNOTs).
     - If $m_i \ge 2$:
       1. *Stage $r = 0$ (on $q_0, q_1$):* `RY(pi)` on $q_0$, `RY(2 * arccos(1 / sqrt(m_i)))` on $q_1$, `CNOT(ctrl=q_1, tgt=q_0)` $\mapsto \frac{1}{\sqrt{m_i}}|1,0\rangle + \sqrt{\frac{m_i - 1}{m_i}}|0,1\rangle$ (`2` 1Q gates, `1` CNOT).
       2. *Stages $r = 1, \dots, m_i - 2$ (for $m_i \ge 3$, on $q_r, q_{r+1}$):* set $\phi_r = -\arcsin(1 / \sqrt{m_i - r})$ (`-sin(phi_r) = 1/sqrt(m_i - r)`, `cos(phi_r) = sqrt((m_i - r - 1)/(m_i - r))`), applying `RY(-phi_r)` on $q_{r+1}$, `CNOT(ctrl=q_r, tgt=q_{r+1})`, `RY(+phi_r)` on $q_{r+1}$, `CNOT(ctrl=q_{r+1}, tgt=q_r)` (`2` 1Q gates, `2` CNOTs per stage; maps $|0,0\rangle \mapsto |0,0\rangle$ and $|1,0\rangle \mapsto \frac{1}{\sqrt{m_i-r}}|1,0\rangle + \sqrt{\frac{m_i-r-1}{m_i-r}}|0,1\rangle$).
     - Independently verified against exact uniform W-state amplitudes across $m \in \{1..8\}$ (`max_diff <= 1.665e-16`) and multi-group + slack `G0=(0,1), G1=(2,3,4), S=(5,)` (`max_diff = 1.665e-16`).
   - **Exact derived preparation gate counts & routing policy:**
     - `init_n_1q` $= \sum_{i: m_i = 1} 1 + \sum_{i: m_i \ge 2} 2(m_i - 1)$
     - `init_ideal_n_2q` $= \sum_{i: m_i \ge 2} (2m_i - 3)$ (`0` for $m_i=1$, `1` for $m_i=2$, `3` for $m_i=3$, `5` for $m_i=4$)
     - **Routing policy on preparation (Policy A — Dynamic Mapping, unified with §3E.3):** Preparation gates pass through the exact same sequential dynamic router (`route_sequence` below), initialized at `pi = [0..n-1]`: for each preparation `CNOT(u_t, v_t)`, shortest-path distance $d_t = d_{G_{\text{dev}}}(\pi_{t-1}[u_t], \pi_{t-1}[v_t])$ inserts $d_t - 1$ SWAPs (`3*(d_t - 1)` physical CNOTs) along the lexicographically smallest shortest path while updating `pi` in place (`pi_after_init` feeds directly into Stage-2 ansatz/QAOA layers). Under contiguous `QuboBuilder` `job_groups`, `d_t = 1` unconditionally on `all_to_all`, `line`, `ring`, and `heavy_hex_like` (`init_routing_swaps = 0`, `pi_after_init = identity`), whereas row-major `grid` ($n \ge 4$, no row wrap) incurs nonzero SWAPs whenever contiguous pairs cross a row boundary ($q_r \bmod \text{cols} = \text{cols} - 1$), computed dynamically (`M-1`; e.g. `n=4 grid` `G0=(0,1,2), S=(3,)` takes `1` SWAP leaving `pi_after_init = [1, 0, 2, 3]` cleanly because moving `1 -> 0` makes `(2, 1)` adjacent at `d(2, 0) = 1`).
     - *V2-spec reconciliation (`D4` / `ADR-0004` / `DEVIATIONS.md`):* V2 §§8.3 & 14.7 (`line 467, line 1203`) list `sum_g (m_g - 1)` as an abstract step cost for `onehot_w`, without accounting for `init_n_1q` or the 2-CNOT cost of stages $r \ge 1$. Numerical search confirms 2 CNOTs cannot reach fidelity `> 0.8727` on $|W_3\rangle$. Phase 5 therefore derives `init_n_1q` and `init_ideal_n_2q` identically from `onehot_prep_ops` across `AnsatzSpec.n_two_qubit`, `circuit_counts`, `qaoa_gate_counts`, and Level-1 noise (`m_i = 2` matches `m_i - 1 = 1` identically; $m_i \ge 3$ adds `m_i - 2` CNOTs).
   - *Exactness & limitation proof:* Any basis state $b$ supported by $|\psi_W\rangle$ satisfies $\sum_{k \in G_i} x_k = 1$ for every job $i$, AND sets every slack qubit $s_{jb} = 0$. Therefore $\sum_{b: \text{one-hot ok}} |\langle b | \psi_W \rangle|^2 = 1.0$ always. **However, `onehot_w` does NOT guarantee backend capacity, global budget, or slack consistency:** e.g. on Golden Vector `G-B` ($2$ jobs, $m_0 = m_1 = 2$, $Q_b = 1$), $|\psi_W\rangle$ places weight $0.25$ on each of `1010, 1001, 0110, 0101`. State `1010` violates $Q_b = 1$, so $p_{\text{alloc\_feas}}(\psi_W) = 0.75 < 1.0$; in slack mode ($s_{jb}=0$ while active jobs use $< Q_j$), $p_{\text{qubo\_consistent}}$ can even be $< p_{\text{alloc\_feas}}$!

### D. VQE Objective, Normalization, and Degeneracy

For diagonal Ising Hamiltonian $H_P$ matching `e_diag = qp.energies()`:
$$E(\theta) = \langle \psi(\theta) | H_P | \psi(\theta) \rangle = \sum_{b=0}^{2^n - 1} p_\theta(b)\, e_b$$
- **`mode="ideal"`:** Evaluates the exact inner product `float(np.dot(probs, e_diag))` (`float64`).
- **`mode="shot"`:** Draws `shots_in_loop` i.i.d. basis indices $b_1, \dots, b_S \sim p_\theta$ using explicit `rng.choice(2**n, size=shots_in_loop, p=probs)` and returns sample mean $\hat{E}_S(\theta) = \frac{1}{S}\sum_{r=1}^S e_{b_r}$ (unbiased estimator of $E(\theta)$).
- **Final sampling:** Always uses finite-shot sampling (`shots_final`) regardless of whether optimisation used `ideal` or `shot` mode.
- **Physical separation:** Low penalised QUBO energy $E(\theta)$ does NOT imply an allocation is feasible or optimal (especially in slack mode with infeasible local traps documented in Phase 3 `FINDINGS.md`: 315/500 instances). Therefore `p_alloc_feas`, `p_qubo_consistent`, and best decoded feasible allocation objective are ALWAYS tracked separately (§5.8).
- **Normalised energy & `e_ub == e_lb` degeneracy:**
  $$\hat{e}(E) = \frac{E - e_{\text{lb}}}{(e_{\text{ub}} - e_{\text{lb}}) + 10^{-12}}$$
  Note §14.8 line 1322 writes `(E - e_lb)/(e_ub - e_lb)` without the `+ 1e-12` epsilon shown in §6.3 line 302. If $Q = 0$ and `e_ub == e_lb` (possible only for trivial constant Hamiltonians), omitting `+ 1e-12` causes `ZeroDivisionError`/`NaN`. Using `(E - e_lb) / (max(0.0, e_ub - e_lb) + 1e-12)` eliminates division-by-zero cleanly while changing non-degenerate scales by $< 10^{-12}$.

### E. QAOA Unitaries, Decompositions, Mixers, and Gate Counts

1. **Cost Unitary $U_C(\gamma) = e^{-i\gamma H_P}$** (dropping physically irrelevant global phase $e^{-i\gamma \cdot \text{offset}}$):
   $$U_C(\gamma) = \left(\prod_{k=0}^{n-1} R_Z^{(k)}(2\gamma h_k)\right) \left(\prod_{\substack{k < l \\ J_{kl} \ne 0}} \exp(-i\gamma J_{kl} Z_k Z_l)\right)$$
   Verification of `exp(-i γ J Z_k Z_l) = CNOT(k, l) · RZ_l(2 γ J) · CNOT(k, l)`:
   On computational basis $|b_k b_l\rangle$, the first `CNOT` maps $|b_k, b_l\rangle \mapsto |b_k, b_k \oplus b_l\rangle$. $R_Z(2\gamma J)$ on target wire $l$ applies phase $\exp(-i \gamma J (1 - 2(b_k \oplus b_l))) = \exp(-i\gamma J z_k z_l)$ because $1 - 2(b_k \oplus b_l) = (1 - 2b_k)(1 - 2b_l) = z_k z_l$. The second `CNOT` restores $|b_k, b_l\rangle$. Independent statevector check matched exact diagonal phase `exp(-i γ J z_k z_l)` to `1.110e-16`.
2. **Mixers:**
   - **Standard `x` mixer:** Starts in `|+⟩^n` (`init_n_1q = n` parallel `H` gates, `init_n_2q = 0`, `init_routing_swaps = 0`), then applies $U_B(\beta) = \prod_{k=0}^{n-1} R_X^{(k)}(2\beta)$. Does NOT conserve per-job Hamming weight (can leak probability out of one-hot subspace). At $\gamma = \beta = 0$, $U(\gamma,\beta) = I \implies$ uniform distribution $2^{-n}$ and energy $\text{mean}(e_{\text{diag}})$.
   - **Optional `xy` mixer:** Starts from `onehot_w` (`onehot_prep_ops` counted once via `init_n_1q`, `init_ideal_n_2q`, `init_routing_swaps`, `init_n_2q` per §3C), then applies intra-group nearest-neighbour terms $e^{-i\beta (X_a X_b + Y_a Y_b)/2}$ over `(G_i[0], G_i[1])` when `m_g == 2` and cyclic pairs `(G_i[m], G_i[(m+1) % m_g])` when `m_g >= 3` (identity on `m_g == 1` groups and slack qubits). Canonical 2-CNOT decomposition per pair `(a, b)`:
     $$(R_X(\tfrac{\pi}{2}) \otimes R_X(\tfrac{\pi}{2})) \cdot \mathrm{CNOT}(a,b) \cdot (R_X(\beta) \otimes R_Z(\beta)) \cdot \mathrm{CNOT}(a,b) \cdot (R_X(-\tfrac{\pi}{2}) \otimes R_X(-\tfrac{\pi}{2}))$$
     independently verified against `expm(-i * beta * (XX + YY)/2)` to `2.29e-16` (`6` 1Q gates and `2` 2Q gates per XY pair). In subspace $\{|01\rangle, |10\rangle\}$, $(XX+YY)/2$ acts as Pauli-$X$, preserving Hamming weight `= 1` in each job group while vanishing on $|00\rangle, |11\rangle$. *Limitation:* preserves assignment one-hot feasibility ONLY; capacity, `global_budget`, and slack consistency can still be violated.
3. **Formal Routing Policy (Policy A — Dynamic Logical-to-Physical Mapping) & Complete Gate Accounting:**
   - **Chosen Routing Policy (Policy A, unified across preparation, VQE ansatz, QAOA cost unitary, and QAOA XY mixer):**
     - **Permutation state:** Maintain bidirectional arrays `pi[logical] -> physical` and `inv_pi[physical] -> logical`, initialized to identity (`[0, 1, ..., n - 1]`) before `prep_ops` and carried continuously across `prep_ops -> body_ops` (with `pi_final` returned by the router). End-of-circuit mapping restoration is NOT performed (`pi_final` maps logical output variables to physical wires `b_log[q] = b_phys[pi_final[q]]`, preserving unitary equivalence $P_{\pi_{\text{final}}^{-1}} U_{\text{phys}} |\psi_{\text{init}}\rangle = U_{\text{log}} |\psi_{\text{init}}\rangle$ identically with zero global phase).
     - **Definition of `d(p_u, p_v)` & deterministic shortest-path selection:** On `G_dev = ({0..n-1}, device_edges(device.topology, n))` (where `all_to_all` has `d(a, b) = 1` for all `a != b`), `d(p_u, p_v)` is the unweighted graph hop length between **current physical wires** $p_u = \pi_{t-1}[u]$ and $p_v = \pi_{t-1}[v]$. When multiple shortest paths exist, deterministic queue **BFS with ascending-sorted adjacency lists** (`sorted(adj[node])`) selects the unique **lexicographically smallest** shortest path $P = (w_0 = p_u, w_1, \dots, w_d = p_v)$.
     - **Dynamic permutation update & physical SWAP decomposition:** For each logical 2Q gate `(u_t, v_t)` (or indivisible 2Q ZZ/XY interaction block `(u_t, v_t)`, which sees `d = 1` on its 2nd `CNOT` once made adjacent):
       - If $d = 1$: `0` SWAPs inserted; execute on physical `(p_u, p_v)` (`pi` unchanged).
       - If $d \ge 2$: for $j = 0, \dots, d - 2$, insert $\mathrm{SWAP}(w_j, w_{j+1})$ and immediately update:
         `la, lb = inv_pi[a], inv_pi[b]; pi[la], pi[lb] = b, a; inv_pi[a], inv_pi[b] = lb, la` (`a=w_j, b=w_{j+1}`).
         This places logical `u_t` at physical `w_{d-1}` adjacent to `v_t` at `w_d = p_v`, leaving the updated `pi` active for every subsequent 1Q (`pi[q]`) and 2Q (`pi[u], pi[v]`) gate. Each SWAP decomposes as `CNOT(a, b) · CNOT(b, a) · CNOT(a, b)` = **3 physical CNOTs** (`0` 1Q gates, `0` phase).
     - **Physical vs Logical Gate Accounting Distinction & Exactness:** Because `compile_and_route(prep_ops + body_ops, device)` tracks exact evolving $\pi_{t-1}$ and emits the physical sequence:
       - `ideal_n_2q`: logical two-qubit gates before routing (`init_ideal_n_2q + body_ideal_n_2q`),
       - `routing_swaps = sum_t (d(pi_{t-1}[u_t], pi_{t-1}[v_t]) - 1)`: exact number of inserted physical SWAPs along shortest paths,
       - `n_2q = ideal_n_2q + 3 * routing_swaps`: **exact physical two-qubit gate count** of the routed physical circuit (and `depth = ASAP(routed_ops)` is its exact physical depth).
     - *V2-plan discrepancy recorded (`D3`/`D4`, `ADR-0004` + `DEVIATIONS.md`):* V2 §14.7 `line 1300`'s static sum `p * sum (d(u, v) - 1)` assumed stale un-updated wire positions without restoration; under dynamic execution it neither gives exact Policy A physical counts (e.g., on `line 0-1-2`: `[(0,2),(1,2)]` has static `1` SWAP vs dynamic `2` SWAPs; `[(0,2),(0,1),(0,2)]` has dynamic `1` SWAP vs stale static `2` vs Policy B restoration `4`) nor exact restoration counts (`2*(d-1)`). Dynamic `route_sequence` replaces the static formula so reported `routing_swaps`, `n_2q`, and `depth` are exact for the executed physical circuit.
   - `IsingProblem` stores `(n, h, J, offset, scale)` without `job_groups` (`D4`). When `mixer == "x"`, `qp`/`job_groups` are optional; when `mixer == "xy"`, one of `qp` or `job_groups` MUST be supplied (else raise `ContractError`).
   - **Unified non-overlapping dictionary schema (`init + body == total`, zero double-counting):**
     - `initial_state_counts(...)` returns `{"init_n_1q", "init_ideal_n_2q", "init_routing_swaps", "init_n_2q", "init_depth"}`.
     - `circuit_counts(spec, qp=None, *, device=None)` returns preparation keys (`init_n_1q`, `init_ideal_n_2q`, `init_routing_swaps`, `init_n_2q`, `init_depth`), body keys (`ansatz_n_1q`, `ansatz_ideal_n_2q`, `ansatz_routing_swaps`, `ansatz_n_2q`, `ansatz_depth`), and exact routed totals (`n_1q`, `ideal_n_2q`, `routing_swaps`, `n_2q`, `depth`). (When `device=None`, `routing_swaps = 0`.)
     - `qaoa_gate_counts(ip, p, device, mixer="x", *, qp=None, job_groups=None)` returns preparation keys (`init_n_1q`, `init_ideal_n_2q`, `init_routing_swaps`, `init_n_2q`, `init_depth`), layer keys (`layers_n_1q`, `layers_ideal_n_2q`, `layers_routing_swaps`, `layers_n_2q`), and exact routed totals (`n_1q`, `ideal_n_2q`, `routing_swaps`, `n_2q`, `depth`), where:
       - `n_1q = init_n_1q + body_n_1q` (`ansatz_n_1q` / `layers_n_1q`)
       - `ideal_n_2q = init_ideal_n_2q + body_ideal_n_2q` (`ansatz_ideal_n_2q` / `layers_ideal_n_2q`)
       - `routing_swaps = init_routing_swaps + body_routing_swaps` (`sum_{t in prep} (d_{t}-1)` + `sum_{t in body} (d_{t}-1)` over continuous `pi`)
       - `n_2q = init_n_2q + body_n_2q` (`== ideal_n_2q + 3 * routing_swaps`)
       - `depth = ASAP(routed_prep_ops + routed_body_ops)` (`ansatz_depth = spec.depth()` matches V2 §14.7).
   - **Per-component ideal counts before routing (`device` sets exact Policy A `routing_swaps` via `route_sequence`):**
     - **`mixer == "x"` (`init="hadamard"`):** `init_n_1q = n`, `init_ideal_n_2q = 0`, `init_routing_swaps = 0`; `layers_n_1q = p * (K_h + |E_J| + n)`, `layers_ideal_n_2q = 2 * p * |E_J|`.
     - **`mixer == "xy"` (`init="onehot_w"`):** `init_n_1q` and `init_ideal_n_2q` from `initial_state_counts("onehot_w", ...)` (§3C); `layers_n_1q = p * (K_h + |E_J| + 6 * |E_xy|)`, `layers_ideal_n_2q = p * (2 * |E_J| + 2 * |E_xy|)`.
   - **Hand-checked Policy A routing verification cases (`route_and_run` verified to `max_sv_diff = 0.0`):**
     - *Single ZZ term ($|h_{\neq 0}|=0, |E_J|=1, n=2$, `x`-mixer, $p$ layers, `all_to_all`):* `n_1q = 2 + 3p`, `ideal_n_2q = 2p`, `routing_swaps = 0`, `n_2q = 2p`.
     - *3-qubit, 2-edge chain ($K_h=3$, `E_J=[(0,1),(1,2)]`, `x`-mixer, `line`, $p$ layers):* all edges adjacent (`d=1`) -> `init_n_1q = 3, layers_n_1q = 8p, n_1q = 3 + 8p`, `ideal_n_2q = 4p`, `routing_swaps = 0`, `n_2q = 4p`, `pi_final = [0,1,2]`.
     - *Non-neighbour line interaction ($n=3$, $K_h=3$, `E_J=[(0,1),(0,2)]`, `x`-mixer, `line`, $p \ge 1$ layers):* Layer 1 routes `(0, 1)` (`0` swaps) then `(0, 2)` (`SWAP(0,1)` -> `1` SWAP, moving `0` to central wire `1`: `pi = [1, 0, 2]`). In all subsequent layers `2..p`, `pi[0]=1` is adjacent to both `pi[1]=0` (`d=1`) and `pi[2]=2` (`d=1`), adding **`0` further SWAPs**! Totals: `n_1q = 3 + 8p`, `ideal_n_2q = 4p`, `routing_swaps = 1` (for ANY $p \ge 1$), `n_2q = 4p + 3`, `pi_final = [1, 0, 2]`.
     - *3-qubit `xy` clique ($G_0 = (0, 1, 2)$, $K_h = 3$, `E_J=[(0,1),(0,2),(1,2)]`, `E_xy=[(0,1),(1,2),(2,0)]`, `line` $0-1-2$, $p=1$):* Prep gives `init_n_1q = 4`, `init_ideal_n_2q = 3`, `init_routing_swaps = 0` (`pi=[0,1,2]`). Cost layer gives `(0,1): 0`, `(0,2): SWAP(0,1) [pi=[1,0,2]]`, `(1,2): SWAP(0,1) [pi=[0,1,2]]` (`2` SWAPs). XY layer gives `(0,1): 0`, `(1,2): 0`, `(2,0): SWAP(2,1) [pi_final=[0,2,1]]` (`1` SWAP). Totals: **`n_1q = 28`**, **`ideal_n_2q = 15`**, **`routing_swaps = 3`**, **`n_2q = 15 + 9 = 24`**, `pi_final = [0, 2, 1]` (`max_sv_diff = 0.0`).

---

## 4. Simulation Architecture & Contracts (§14.7)

- **`GateOp`, `AnsatzSpec`, `fixed_hea`, `device_edges`, `OptimizerDeviceSpec`:**
  - `AnsatzSpec`: immutable (`frozen=True`), JSON round-trippable (`to_dict`/`from_dict`), ASAP qubit-layer `depth()` (ignoring init), `n_params()` counting parametrised `RX`/`RY`/`RZ` ops, `n_two_qubit(qp)` returning entangler count `+ init_ideal_n_2q` from `initial_state_counts(self.init, self.n_qubits, qp=qp)` (`sum_{m>=2} (2m - 3)` when `init == "onehot_w"`, raising `ContractError` if `init == "onehot_w"` and `qp is None` — see §14 `D4`). Note `"CRY"` is preserved in `GateKind` and `circuit_counts` (`CRY -> 2` two-qubit gates) per §14.7, but Phase 5 simulation engines and `fixed_hea` explicitly reject `"CRY"` with `ContractError` until Phase 11 Extension E1 (`D4`).
  - `fixed_hea(n, layers, edges, init="hadamard")`: per layer, `RY` on `0..n-1` (`n` params) then `CZ` over `sorted(edges)` (`n_params = n * layers`).
  - `device_edges(topology, n)`: deterministic undirected sorted synthetic edge list `(u, v)` (`u < v`) for `all_to_all`, `line`, `ring`, `grid` ($\lfloor \sqrt{n} \rfloor \times \lceil n/\lfloor \sqrt{n} \rfloor \rceil$), and `"heavy_hex_like"` (`degree <= 3` strictly enforced via path edges `(q, q+1)` for `0 <= q < n-1` plus disjoint ladder bridges `(8k, 8k+4)` when `8k+4 < n` and `(8k+2, 8k+6)` when `8k+6 < n`, bounding every node's degree to at most `3`; Phase 2 `envs/noise.py` remains untouched, see `D3`).
- **`FastSimEngine` vs `PennyLaneEngine`:**
  - `FastSimEngine(n)`: enforces `1 <= n <= QUBIT_CAP_HARD`, `assert_memory_ok(n, len(spec.ops), "numpy")`, computes exact `complex128` statevector & `float64` `probs`. Default speed engine for Track A & QAOA.
  - `PennyLaneEngine(n, device="default.qubit")`: supports `"default.qubit"` and `"lightning.qubit"` (`qml.StatePrep` + ops + `qml.probs`). Uses PyTorch interface + `diff_method="backprop"` in `value_and_grad`. Because `pennylane-lightning==0.45.0` raises `QuantumFunctionError` with `diff_method="backprop"`, `value_and_grad` REQUIRES `self.device == "default.qubit"` and raises `ContractError` cleanly if called on `"lightning.qubit"` (`D2`). Validates `max_abs_diff < 1e-9` across **100 random circuits** for `n ∈ {4, 8, 12}` against `FastSimEngine`.
- **Level-1 Noise Consistency & Level-2 Density-Matrix Reference (§8.3, §14.7):**
  - Shared helper `apply_level1_noise(p_ideal, n, total_n_1q, total_n_2q, device)` computes `lam = (1 - p1q)**total_n_1q * (1 - p2q)**total_n_2q`, mixes `p_depol = lam * p_ideal + (1 - lam) / 2**n`, and applies per-qubit readout flip `R = [[1 - p_ro, p_ro], [p_ro, 1 - p_ro]]` across axes `0..n-1` via tensor contraction.
  - **Single-source, zero double-counting invariant:** Both `NoisyEngineWrapper` and `run_qaoa` pass complete **total** gate counts `(n_1q, n_2q) = (init + body)` directly into `apply_level1_noise`, NEVER adding `init_n_1q` or `init_n_2q` outside `circuit_counts` / `qaoa_gate_counts`:
    - `NoisyEngineWrapper(inner_engine, device, *, qp=None, init_n_1q=None, init_n_2q=None)` preserves `Engine.probs(spec, theta, init_state)`: when `device.noise_level == 1`, if `qp is not None` or `spec.init in ("zero", "hadamard")`, it calls `counts = circuit_counts(spec, qp, device=device)` (obtaining complete `(init + routed body)` totals without double-counting, including `init_n_1q = 0` or `n` and routed `ansatz_n_2q`); if `qp is None` and `spec.init == "onehot_w"`, both `(init_n_1q, init_n_2q)` MUST be supplied explicitly (adding `ansatz_*` from `circuit_counts` body keys + explicit `init_*`, or raising `ContractError` if missing). Note `init_n_1q = n` for `hadamard` and `sum_{m=1} 1 + sum_{m>=2} 2(m-1)` for `onehot_w` are always included!
    - **`run_qaoa` Level-1 parity:** When `device.noise_level == 1`, `run_qaoa` computes `counts = qaoa_gate_counts(ip, p, device, mixer, qp=qp)` and calls the exact same `apply_level1_noise(p_ideal, n, counts["n_1q"], counts["n_2q"], device)`, covering both `"x"` (`init_n_1q = n` Hadamards) and `"xy"` (`init_n_1q`, `init_n_2q` from `onehot_prep_ops` + routed layers).
  - **Analytical noise invariants:**
    1. *Zero noise (`p1q == 0, p2q == 0, p_ro == 0`):* $\lambda = 1.0$, $R = I_2^{\otimes n} \implies p_{\text{noisy}} == p_{\text{ideal}}$ identically (verified for both `NoisyEngineWrapper` and `run_qaoa` even when `noise_level == 1`).
    2. *Strict monotonicity in preparation & circuit gates:* For any non-uniform $p_{\text{ideal}}$ and $p_{1q} > 0$ or $p_{2q} > 0$, increasing either preparation gates (`n` Hadamards under `"hadamard"`/`x`, or job group sizes $m_i$ under `"onehot_w"`/`xy`) or circuit layers/swaps strictly reduces $\lambda$ and pulls $p_{\text{depol}}$ strictly closer to uniform $2^{-n}$.
  - `DensityMatrixReference`: strictly `n <= 8` (raises `QubitBudgetExceeded(n, 8)` for `n > 8`); evolves `4^n` (`(2^n, 2^n)` `complex128`) density matrix initialized from `|psi0><psi0|` via exact prep gates or prepared statevector, applying exact Kraus 1-qubit depolarising ($\mathcal{E}_1(\rho) = (1-p_1)\rho + \frac{p_1}{3}\sum_{P\in\{X,Y,Z\}} P\rho P$) after each 1Q gate, 2-qubit depolarising ($\mathcal{E}_2(\rho) = (1-p_2)\rho + \frac{p_2}{15}\sum_{P\ne I} P\rho P$) after each 2Q gate, and symmetric readout bit-flip probabilities on diagonal `np.real(np.diag(rho))`.
  - **50-case validation (`n <= 8`):** measures and logs `TV(p_L1, p_L2) = 0.5 * sum |p_L1 - p_L2|` and `|p_alloc_feas_L1 - p_alloc_feas_L2|` directly to `docs/FINDINGS.md` with **no pass/fail threshold** (V2 §14.7 & Gate 5).

---

## 5. VQE, QAOA & Identified API Inconsistencies (§14.7–§14.8)

### Optimizers & Budget Semantics
- `VQEConfig.optimizer ∈ {"cobyla", "adam", "spsa"}`:
  - **`cobyla`:** SciPy `minimize(..., method="COBYLA", options={"rhobeg": 0.5, "maxiter": ...})` wrapped with hard evaluation counter `n_evals <= max_evals` and `time.perf_counter()` safety guard `time_limit_s`. Works in both `ideal` and `shot` modes on any `Engine`.
  - **`spsa`:** Deterministic 2-eval finite-difference stochastic perturbation step using explicit `rng` (no global RNG). Works in both `ideal` and `shot` modes on any `Engine`.
   - **`adam`:** PyTorch Adam (`lr=cfg.adam_lr`) using `PennyLaneEngine.value_and_grad(...)` ONLY when `isinstance(engine, PennyLaneEngine)` with `engine.device == "default.qubit"`, `cfg.mode == "ideal"`, and `noise_level == 0` (`D2`); passing `FastSimEngine`, `lightning.qubit`, `cfg.mode == "shot"`, or `NoisyEngineWrapper` with `adam` MUST raise `ContractError` (unless explicitly extended in an ADR).
- **Evaluation-budget discipline:** `max_evals` counts **every** circuit/probability evaluation pass (initial point + optimizer objective calls + backprop forward/grad pass; when DDQN construction exists in Phase 6, `max_evals - construction_evals` is passed to `run_vqe`). Final `shots_final` sampling uses `p*` at `theta_best` separately per §6.4 line 335.
- **Termination conditions (`run_vqe`):** stops cleanly on first of: (a) `n_evals >= max_evals`; (b) `wall_s >= time_limit_s` (`timed_out = True`); (c) rolling-window convergence over `patience` evaluations (`k >= patience` and `best_norm[k - patience] - best_norm[k] < tol`, matching V2 §5.8 line 211; `converged = True`). `energy_trace` stores best-so-far energy (`monotone non-increasing`).

### Mandatory API Inconsistency Analysis (`D1`–`D4`)

1. **`D1` — Dedicated `QAOAResult` Structural Peer for `run_qaoa`:**
   - `VQEResult` (§14.8) requires `spec: AnsatzSpec` and `counts: dict` (`circuit_counts(...)`), whereas `run_qaoa(qp, p, cfg, rng, device, mixer)` optimizes a problem-dependent phase-separation unitary (`2p` `(gamma, beta)` parameters) whose `ZZ` and `XY` blocks are not primitive `GateOp` kinds (`RX, RY, RZ, CNOT, CZ, CRY`), and whose gate counts come from `qaoa_gate_counts(...)`.
   - *Design resolution (`D1`, `ADR-0004` + `CONTRACT_CHANGES.md`):* Introduce dedicated `QAOAResult` sharing the `13` non-`spec` fields (`theta, energy_trace, best_energy, best_energy_norm, probs, samples, n_evals, laptop_wall_s, converged, timed_out, p_alloc_feas, p_qubo_consistent, counts`) of V2 §14.8's `14`-field `VQEResult` (`p: int`, `mixer: Literal["x", "xy"]`, `device: OptimizerDeviceSpec`, plus optional `spec: AnsatzSpec | None = None`). Keep `VQEResult.spec: AnsatzSpec` strictly non-optional on `VQEResult` rather than relaxing VQE's contract merely to accommodate QAOA.
2. **`D2` — `PennyLaneEngine.value_and_grad` `init_state`, `default.qubit`-only `adam`, & `NoisyEngineWrapper` Prep Metadata:**
   - `Engine.probs(spec, theta, init_state)` accepts `init_state: np.ndarray`, whereas §14.7 line 1277 defines `PennyLaneEngine.value_and_grad(self, spec, theta, e_diag)` without `init_state`; additionally `lightning.qubit` rejects `diff_method="backprop"`.
   - *Design resolution (`D2`, `ADR-0004`):* Add optional `init_state: np.ndarray | None = None` to `PennyLaneEngine.value_and_grad` (requiring `device == "default.qubit"`, synthesizing `zero`/`hadamard` when `None`, raising `ContractError` for `onehot_w` without `init_state`), enforcing `adam` exclusively on `PennyLaneEngine("default.qubit")` + `mode="ideal"` + `noise_level == 0`. Validate explicit `init_state` shape `(2**n,)` and unit norm. Clarify `Engine.probs(spec, theta, init_state)` treats supplied `init_state` as authoritative. Add optional `qp: QuboProblem | None = None, init_n_1q: int | None = None, init_n_2q: int | None = None` on `NoisyEngineWrapper.__init__` so complete initial-state gate counts feed `apply_level1_noise`.
3. **`D3` — Synthetic `heavy_hex_like` Degree `<= 3` (`envs/noise.py` Preserved):**
   - `envs/noise.py:62-67` (`line 65`) uses overlapping `range(0, n-4, 4)` bridges yielding degree `4` on shared bridge nodes. Phase 5 `device_edges("heavy_hex_like", n)` strictly enforces `degree <= 3` via disjoint synthetic bridges `(8k, 8k+4)` and `(8k+2, 8k+6)` (`all_to_all`, `line`, `ring`, `grid` exact), without altering Phase 2 `envs/noise.py`.
4. **`D4` — Input Validation, Complete Init Gate Accounting, `"CRY"` Guard & `1e-12` Safeguard:**
   - Add `*, qp: QuboProblem | None = None, job_groups: tuple[tuple[int, ...], ...] | None = None` to `qaoa_gate_counts` (`ContractError` if `mixer == "xy"` and both missing); add `*, device: OptimizerDeviceSpec | None = None` optional keyword parameter on `circuit_counts`.
   - Derive `init_n_1q` and `init_n_2q` directly from implemented prep circuits (`hadamard`: `(n, 0)`; `onehot_w`: `sum_{m=1} 1 + sum_{m>=2} 2(m-1)` 1Q and `sum_{m>=2} (2m-3)` 2Q, documenting the `m >= 3` primitive CNOT difference vs V2 §8.3/§14.7's abstract `sum_g (m_g - 1)` step count in `ADR-0004` + `DEVIATIONS.md`).
   - Require `qp` when `spec.init == "onehot_w"` in `n_two_qubit` (`ContractError` if missing); reject `"CRY"` execution prior to Phase 11 E1; guard `best_energy_norm = (best_energy - qp.e_lb) / (max(0.0, qp.e_ub - qp.e_lb) + 1e-12)`.

---

## 6. Candidate Sampling and Allocation Decoder (§14.8)

- **Sampling (`sampling.py`):** Draw `samples` shape `(shots_final, n)` `uint8` via `rng.choice(1 << n, size=shots_final, p=probs)` converted via `bits_matrix(n)[idx]` (respecting MSB-first ordering). Aggregate identical bitstrings deterministically via `(unique_bits, counts)` maintaining `sum(counts) == shots_final`.
- **Decoding (`decoder.py`):**
  - `decode_bits(bits, qp) -> Allocation`: strictly validates 1D shape `(qp.n,)` and exact binary `{0, 1}` values (reusing Phase 3 `QuboProblem.decode(bits)` which delegates to `check_allocation(qp.instance, assign)`).
  - Never uses penalised QUBO energy to infer feasibility; `consistent = bool(alloc.feasible and slack_bits_match_unused_capacity)`.
- **Candidate Ranking (`rank_candidates(samples, qp, top_k=64)`):**
  - Validates `samples` shape `(S, qp.n)` and binary values; handles empty `samples` (`S == 0`) by returning `[]`.
  - Computes per-unique-bitstring `(qubo_energy, feasible, consistent, objective = alloc.objective if feasible else None, count)`.
  - Sorts deterministically with key:
    `(0 if c.feasible else 1, c.objective if c.feasible else c.qubo_energy, -c.count, tuple(c.bits.tolist()))`
    matching exact V2 policy: (1) feasible before infeasible, (2) feasible by ascending raw objective, (3) ties by descending sample count (then deterministic lexicographical bitstring tie-break), (4) infeasible ranked after feasible by ascending QUBO energy. Truncates to `[:top_k]`.
  - `best_feasible(cands)` returns the first feasible `Candidate` or `None`.

---

## 7. Resource Accounting & MacBook Air M2 Feasibility

Using V2 §5.9 model ($\text{peak}(n, g, \text{mode}) = w_{\text{sim}} M(n) + [\text{backprop}] \cdot g M(n) + 24\cdot 2^n + n\cdot 2^n$) and Phase 0 measurements in `calibration.json` ($g=24$, baseline Python+Torch RSS `~286.6 MiB`, `MEM_CEILING_MB = 512 MiB`):

| $n$ | $M(n)$ (`complex128`) | NumPy Peak Est (`MiB`) | Measured `FastSim` (`ms/eval`) | Backprop Peak Est (`MiB`) | Measured PennyLane (`ms`) | Measured Lightning (`ms`) | Measured Backprop (`ms`) | Density Matrix `4^n·16 B` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1 KiB | 0.0048 | 0.094 | 0.0292 | 0.984 | 0.464 | 2.520 | 64 KiB (`0.06 MiB`) |
| 8 | 4 KiB | 0.0195 | *(interpolated)* | 0.1172 | — | — | — | **1.00 MiB** (cap `n <= 8`) |
| 9 | 8 KiB | 0.0396 | 0.180 | 0.2349 | 1.601 | 0.649 | 4.056 | *(forbidden)* |
| 12 | 64 KiB | 0.3281 | 0.587 | 1.8906 | 3.417 | 0.889 | 7.287 | *(forbidden)* |
| 14 | 256 KiB | **1.3438** | **1.504** | **7.5938** | **5.217** | **1.347** | **14.070** | *(forbidden)* |

- **Probability & Sample Storage (`n=14`):** `probs` is `2^14 * 8 B = 128 KiB`; `samples` at budget level 2 (`shots_final = 2048`) is `2048 * 14 B = 28 KiB`; working RSS measured in Phase 0 at `n=14` was `286.80 MiB` (NumPy) and `409.56 MiB` (PennyLane+Torch), safely inside `MEM_CEILING_MB = 512 MiB`. *(Phase 5 Gate 5 will measure live RSS at `n=14` via a soft assertion `peak_rss <= 1.25 * est + baseline`.)*
- **Track-A Runtime Projection (MacBook Air M2 — Theoretical Extrapolation vs Measured Calibration):**
  - *Measured microbenchmark status (`calibration.json`, Phase 0):* `FastSimEngine` single-circuit probability evaluation is `0.094–1.504 ms` for `n ∈ {6..14}`. Track-A end-to-end episode/suite wall times are **unmeasured** prior to Phase 5 Gate 5.
  - *Theoretical estimate per Track-A run:* at budget levels `{0: 60, 1: 150, 2: 300}` evals using `FastSimEngine` plus QUBO/Python loop overhead (`~0.5 ms/eval`), an individual run is projected at **`~0.1–0.3 s`**:
    - `smoke` (5 classes × 10 instances × 9 quantum methods × 1 budget = `450` runs): `450 × (0.1–0.3 s)` = **`45–135 s`** (`0.75–2.25 min`, single-worker theoretical projection).
    - `standard` (500 instances × 3 budget levels × 9 methods × 2 noise levels = `27,000` runs): `27,000 × (0.1–0.3 s)` = **`2,700–8,100 s` (`45–135 min`)** single-worker; across `4` workers: `11.25–33.75 min` ideal linear scaling (`~15–45 min` realistic assuming `~3x` multiprocessing throughput). QAOA wall times on `n=14` must avoid building full `(2^n, 2^n)` dense matrices; use tensor-axis RX/ZZ updates exclusively so Track A stays within budget (measured wall times to be recorded in Gate 5 / `docs/FINDINGS.md`).

---

## 8. Fallback, `solve_round`, and Oracle Boundaries (§10.3)

Phase 5 populates the `route == "quantum_first"` path in `src/qrapid/solvers/fallback.py` (when `controller` is a fixed-HEA adapter or `None -> fixed_hea(n, layers=2, edges=device_edges(opt_dev.topology, n))` while Phase 6 `ddqn` remains `0` bytes):
1. `route == "classical"` -> unchanged (`PPO_CLASSICAL_ONLY`).
2. `qubit_count(inst) > cfg.qubit_cap_hard` or `QubitBudgetExceeded` -> CP-SAT (`QUBIT_CAP`), else greedy/defer_all (`CPSAT_FAILED_GREEDY`).
3. Compile `qp = QuboBuilder(cfg.penalties, qubit_cap=cfg.qubit_cap_hard).build(inst)` (`tune=False` online always!).
4. Run VQE (`FastSimEngine` / `NoisyEngineWrapper`) under `cfg.budgets[budget_level]`. On any runtime exception -> catch & log traceback -> CP-SAT (`FallbackReason.VQE_EXCEPTION`).
5. Rank `cands = rank_candidates(vqe_res.samples, qp, top_k=64)`; `q = best_feasible(cands)`. **Before any fallback merge**, record `p_alloc_feas`, `p_qubo_consistent`, `quantum_candidate_feasible`, `quantum_candidate_objective`.
6. If `q is None`: trigger CP-SAT fallback with `VQE_TIMEOUT` if `vqe_res.timed_out` else `NO_FEASIBLE_CANDIDATE`. On CP-SAT fallback (`QUBIT_CAP`, `VQE_EXCEPTION`, `VQE_TIMEOUT`, `NO_FEASIBLE_CANDIDATE`), `RoundSolution.modelled_latency_s = vqe_modelled_latency_s + cpsat_wall_s`.
7. If `quality_guard_tau is not None` and `q.objective - greedy_sol.objective > tau * max(1.0, abs(greedy_sol.objective))`: trigger `greedy` with `QUALITY_GUARD`, adding `greedy_wall_s` to `modelled_latency_s`.
8. Oracle solutions (`brute_force` / `benchmark_oracle=True`) are restricted strictly to offline metrics/Track-A gaps; never fed to online ranking, controller selection, or PPO telemetry.

---

## 9. Track-A Benchmark Harness (`envs/instance_factory.py`, `experiments/track_a_solver_benchmark.py`)

Generates deterministic static benchmark suites across five classes (`A1_tiny` n≈9 pairwise, `A2_small` n=12, `A3_max` n=14, `A4_slack` binding slack `n<=14`, `A5_tight` heavy `DEFER`), derived strictly from disjoint per-split `SeedSequence` streams (`train`, `val`, locked `test` requiring `--final`). Evaluates all 14 comparators (`vqe_fixed_hea_L{2,3}`, `vqe_fixed_hea_onehot_L{2,3}`, `qaoa_p{1,2,3}`, `qaoa_xy_p{1,2}`, `greedy`, `local_search`, `random_sampling_1x`, `random_sampling_10x`, `cpsat_window`, plus evaluation-only `brute_force` oracle for `norm_gap`) at matched budget levels (`configs/solver_budgets.yaml`), emitting all `18` `SolverMetrics` columns cleanly plus `config_snapshot.yaml`, `manifest.json`, and §14.1 provenance metadata (`system, split, config_id, seed, solver_mode, observation_mode, git_hash, config_hash`) without any quantum advantage claim.

---

## 10. Phase 5 Verification & Test Matrix (`tests/test_phase5_quantum_engines_vqe.py`)

Planned tests before coding (all analytic/reference-checked, zero Phase 6–12 imports):
1. `RX/RY/RZ` matrix & tensordot statevector tests vs analytical $2 \times 2$ / $4 \times 4$ matrices, plus `AnsatzSpec.to_dict`/`from_dict`, `device_edges` determinism and degree bounds (`heavy_hex_like <= 3`), `circuit_counts`, and explicit `"CRY"` execution rejection (`ContractError`).
2. `CNOT/CZ` computational basis truth-table tests (explicit MSB-first checks).
3. Circuit unitarity & probability normalization (`|sum(probs) - 1.0| < 1e-12`).
4. **100-case parity:** `FastSimEngine` vs `PennyLaneEngine` (`max_abs_diff < 1e-9`) across `n ∈ {4, 8, 12}` + `PennyLaneEngine.value_and_grad` finite-difference check (`default.qubit` passes; `lightning.qubit` rejected cleanly).
5. `initial_state` normalization (`zero`, `hadamard`, `onehot_w`).
6. `onehot_w` exact support test: $\sum_{\text{one-hot ok}} p = 1.0$, slack bits zero, AND capacity-binding instance demonstrating $p_{\text{alloc\_feas}}(\psi_W) < 1.0$ (`G-B`: `0.75`).
7. Ising/QUBO energy equivalence across all $2^n$ basis states inside VQE/QAOA (`< 1e-12`), plus explicit result metric checks (`p_alloc_feas == float(np.sum(probs[qp.feasible_mask()]))` and `p_qubo_consistent <= p_alloc_feas`).
8. VQE energy expectation correctness on analytically solvable 2- and 3-qubit Hamiltonians.
9. VQE `energy_trace` monotonicity, variational bound (`best_energy >= min(e_diag) - 1e-9`), and all three stopping rules (`max_evals`, `time_limit_s` timeout, rolling `patience` convergence), plus `e_ub == e_lb` degeneracy check.
10. Shot-mode & final-sampling RNG determinism (`mode="shot"` reproducible by seed, Adam rejected cleanly in `shot`/`FastSimEngine`/`NoisyEngineWrapper` modes).
11. QAOA `γ = β = 0` uniform distribution (`E = mean(e_diag)`), `CNOT-RZ-CNOT` ZZ identity (`< 1e-12`), and `xy` mixer Hamming-weight preservation (`0` mass outside one-hot subspace from `onehot_w`).
12. Hand-checked initial-state & Policy A dynamic routing accounting (`x` & `xy`):
    - Analytical `initial_state_counts`: `zero` `(0, 0)`, `hadamard` `(n, 0, depth=1)`, and `onehot_w` exact statevector verification (`max_diff < 1e-12` across `m=1..5` and multi-group + slack) alongside exact `{RY, CNOT}` counts (`init_n_1q`, `init_ideal_n_2q = sum_{m>=2}(2m-3)`, `init_routing_swaps`, `init_n_2q`).
    - Explicit Policy A routing & unitary equivalence tests (8 required cases):
      1. Non-adjacent 2Q gate on `line` (`CNOT(0, 2)` on `n=3`: `routing_swaps = 1`, `n_2q = 4`, `pi = [1, 0, 2]`).
      2. Two consecutive non-adjacent gates sharing a logical qubit (`[(0, 2), (1, 2)]` -> `2` SWAPs; `[(0, 3), (0, 2)]` tracking evolving `pi`).
      3. Dynamic Policy A vs Policy B restoration (`[(0, 2), (0, 1), (0, 2)]` on `line`: Policy A takes `1` SWAP vs `4` SWAPs for restoration).
      4. Row-major `grid` row-boundary op (`n=6`, `CNOT(2, 3)`: `2` SWAPs, `pi = [1, 2, 0, 3, 4, 5]`).
      5. Routed `onehot_w` preparation (`n=4 grid`, `G0=(0,1,2), S=(3,)`: `init_routing_swaps = 1`, `init_n_2q = 6`, `pi = [1, 0, 2, 3]`, forwarding `pi` to subsequent ops).
      6. `xy` mixer with cyclic pairs (`3`-qubit clique `line`, `p=1`: `init_routing_swaps = 0`, `layers_routing_swaps = 3`, `n_1q = 28`, `ideal_n_2q = 15`, `n_2q = 24`, `pi = [0, 2, 1]`; `ContractError` if `qp`/`job_groups` omitted).
      7. Final permutation `pi` / `inv_pi` bijection and logical output bitstring unpermutation consistency.
      8. Unitary/statevector equivalence $P_{\pi^{-1}} U_{\text{phys}} |\psi_{\text{init}}\rangle == U_{\text{log}} |\psi_{\text{init}}\rangle$ (`max_sv_diff < 1e-12`, `0` global phase) across all routed tests, plus `routing_swaps == 0` on `all_to_all`, `3`-qubit/`2`-edge `ideal_n_2q = 4p`, and `E_J=[(0,1),(0,2)]` `routing_swaps = 1` across `p=1,2`.
13. Level-1 noise consistency (`NoisyEngineWrapper` + shared `run_qaoa` `apply_level1_noise`) vs Level-2 (`DensityMatrixReference`, `n<=8` cap enforced):
    - Exact shared-helper parity (`NoisyEngineWrapper` vs `run_qaoa` given identical Policy A routed totals `(n_1q, n_2q)`);
    - Zero-noise identity (`p1q = p2q = p_ro = 0 => max_diff == 0.0` at `noise_level == 1`);
    - No double-counting of `init_n_1q` / `init_n_2q` and strict monotonic decay when increasing preparation gates, circuit gates, or Policy A routing SWAPs under nonzero noise;
    - 50-case `TV` & `Δp_alloc_feas` recorded to `docs/FINDINGS.md`.
14. `rank_candidates` exact ordering (feasible ascending objective, tie-break descending count, infeasible ascending QUBO energy), empty/malformed sample checks.
15. `decode_bits` 100% agreement with `check_allocation` & `QuboProblem.decode` (`DEFER` + slack bits ignored in feasibility, enforced in consistency).
16. Budget enforcement (`n_evals <= max_evals` across `COBYLA`, `SPSA`, `Adam`).
17. `solve_round` fallback integration (`VQE_TIMEOUT`, `VQE_EXCEPTION`, `NO_FEASIBLE_CANDIDATE`, `QUALITY_GUARD`, `QUBIT_CAP` preserving `quantum_candidate_*` before fallback merge and adding fallback solver wall time to `modelled_latency_s`).
18. `QUBIT_CAP_HARD = 14`, `MEM_CEILING_MB = 512`, and DensityMatrix `n <= 8` enforcement, plus Gate 5 soft RSS check (`<= 1.25 * est + baseline`) and Gate 5 soft runtime check (`<= 2x` Phase 0 `calibration.json` ms/eval at `n=14`).
19. Fixed-seed end-to-end Track-A harness test matching budget levels (`random_sampling_1x == shots_final`, `10x == 10*shots_final`, plus `manifest.json` & `config_snapshot.yaml` provenance emission).
20. Cross-cutting static import-graph & global-RNG scan ensuring zero imports from `agents.{ddqn,ppo_train,circuit_controller,features,rewards}`, `surrogate`, `raqo`, `api`, or `extensions`.

---

## 11. Carried-Forward Phase 4 Residual Items

Tracked cleanly for Phase 10 without altering Phase 4:
- **`R-1`:** Standalone `--stages aggregate` leaves `trace_set_hash` empty in `manifest.json` (`experiments/run_all_benchmarks.py:183-194`); resolve when implementing full multi-stage `--resume` in Phase 10.
- **`R-2`:** `cohens_dz` returns `±math.inf` on constant non-zero paired differences; Phase 10 `aggregate_and_plot.py` exporters must convert/guard `math.isinf` before strict JSON (`allow_nan=False`) writes.
- **`R-3`:** `run_classical_s1_episode` parses `configs/objective_presets.yaml` once per tick (`schedulers.py:448`); low-priority optimization deferred.

---

## 12. Exact Phase 5 File Plan (Upon Human Approval)

- **Implement:**
  - `src/qrapid/quantum/ansatz.py`
  - `src/qrapid/quantum/engines.py`
  - `src/qrapid/quantum/resources.py`
  - `src/qrapid/quantum/vqe.py`
  - `src/qrapid/quantum/qaoa.py`
  - `src/qrapid/quantum/sampling.py`
  - `src/qrapid/quantum/decoder.py`
  - `src/qrapid/envs/instance_factory.py` (Track-A `A1..A5` generator only; no RL env)
  - `experiments/track_a_solver_benchmark.py` (fixed classical/quantum comparators only)
  - `src/qrapid/solvers/fallback.py` (wire `quantum_first` steps 3–10 for fixed HEA without touching `classical` path)
  - `tests/test_phase5_quantum_engines_vqe.py`
  - `docs/adr/ADR-0004-phase5-quantum-engines-vqe-qaoa.md`, `docs/CONTRACT_CHANGES.md`, `docs/DEVIATIONS.md`, `docs/FINDINGS.md`, `docs/THREATS_TO_VALIDITY.md`
- **Strictly untouched (`0` bytes):** `agents/{__init__,circuit_controller,ddqn,features,ppo_train,rewards}.py`, `envs/{circuit_env,qaas_env}.py`, `surrogate/*`, `raqo/*`, `api/*`, `extensions/*`, `tracking/*`.

---

## 13. Scientific Validity & Threats to Validity

- Exact statevector / analytic `E(θ)` optimization (`mode="ideal"`) does NOT reflect finite-shot hardware optimization; `shot` mode sensitivity and final finite-shot sampling expose shot degradation transparently.
- Level-1 global depolarising noise (`NoisyEngineWrapper`) flattens probability distributions uniformly and cannot model coherent errors or crosstalk; Level-1 vs Level-2 (`DensityMatrixReference`) discrepancy is explicitly measured and reported (`n <= 8`).
- Classical simulation wall-clock (`FastSimEngine` ~1.5 ms at `n=14`) is reported solely for laptop overhead analysis, NEVER as hardware execution time or quantum advantage evidence (§17.4).

---

## 14. Design Decisions & ADR-0004 Record (`D1`–`D5`)

1. **`D1` (Dedicated `QAOAResult` Structural Peer):** Introduce dedicated `QAOAResult` sharing the `13` non-`spec` fields of `VQEResult` (`theta, energy_trace, best_energy, best_energy_norm, probs, samples, n_evals, laptop_wall_s, converged, timed_out, p_alloc_feas, p_qubo_consistent, counts`) plus `(p, mixer, device, spec: AnsatzSpec | None = None)`. Keep `VQEResult.spec: AnsatzSpec` strictly non-optional (`ADR-0004` + `CONTRACT_CHANGES.md`).
2. **`D2` (`PennyLaneEngine.value_and_grad`, `adam` & Level-1 Prep Metadata):** Support validated optional `init_state: np.ndarray | None = None` on `PennyLaneEngine.value_and_grad`; restrict `adam`/backprop to `device == "default.qubit"`, `mode == "ideal"`, `noise_level == 0`; supply complete initial-state preparation metadata (`qp` or explicit `(init_n_1q, init_n_2q)`) to `NoisyEngineWrapper` / `apply_level1_noise`.
3. **`D3` (Synthetic `degree <= 3` `heavy_hex_like` Topology):** Implement deterministic synthetic `heavy_hex_like` (`degree <= 3` via `(q, q+1)` + disjoint bridges `(8k, 8k+4)` and `(8k+2, 8k+6)`) in `quantum/ansatz.device_edges`; leave Phase 2 `envs/noise.py` unchanged (`ADR-0004` + `DEVIATIONS.md`).
4. **`D4` (Validation, Corrected Init Accounting, `"CRY"` Guard & `1e-12` Safeguard):** Enforce strict input validation, `qp`/`job_groups` requirement for `xy` accounting, `"CRY"` execution rejection until Phase 11 E1, `(E - e_lb)/(max(0.0, e_ub - e_lb) + 1e-12)` normalization, and derive exact preparation counts from implemented `{H}` and `{RY, CNOT}` circuits (`init_n_1q` and `init_ideal_n_2q = sum_{m>=2}(2m - 3)`, recording the primitive CNOT reconciliation with V2 §§8.3/14.7's abstract `sum_g (m_g - 1)` formula in `ADR-0004` + `DEVIATIONS.md`).
5. **`D5` (Static Track-A `instance_factory.py` Scope):** Implement only the static Track-A `envs/instance_factory.py` (`A1_tiny..A5_tight`) in Phase 5; leave Phase 6 RL environments (`envs/circuit_env.py`, `envs/qaas_env.py`) at `0` bytes.

---

## 15. Design Review Recommendation

- **Recommendation:** **`PROCEED` (approved by project owner on 2026-12-16 with `D1`–`D5` and Policy A dynamic mapping).**
- **Decision:** `PROCEED`
- **Reviewer:** Project owner + Independent R2 Audits (Rounds 1–6)
- **Date:** 2026-12-16

---

## 16. Revision History & Traceability

- **Draft 1 (2026-12-16):** Initial Phase 5 R2 design review document produced from verified Phase 4 baseline `db6eca93927c80693d957e92ff637a42b4ab4282`.
- **Round-1 Independent Review (`REVISE`):** Identified 2 HIGH (`H-1`: `NoisyEngineWrapper`/QAOA Level-1 `onehot_w` gate count propagation; `H-2`: `qaoa_gate_counts` access to `job_groups` and exact `xy` equations), 3 MEDIUM (`M-1`: `n=8` backprop memory typo `0.1143 -> 0.1172 MiB`; `M-2`: missing Gate 5 test matrix assertions for `p_alloc_feas`, `routing_swaps == 0`, soft runtime limit, and `AnsatzSpec`/`device_edges`; `M-3`: `lightning.qubit` backprop incompatibility), and 2 LOW (`L-1`, `L-2`: `SolverMetrics` `18` named fields, `agents/__init__.py` vs `observable.py`, `noise.py:62-67`, `heavy_hex_like` formula, `"CRY"` guard, rolling `patience` window, fallback `modelled_latency_s`, Track-A provenance artifacts).
- **Draft 2 (2026-12-16):** Addressed `H-1`, `H-2`, `M-1`, `M-2`, `M-3`, `L-1`, and `L-2` in §§1–15 above and verified the `xy` 2-CNOT decomposition mathematically to `2.29e-16`. Preserved `Decision: PENDING`.
- **Round-2 Independent Review (`REVISE`):** Verified `H-1..L-2` and all Draft 2 math/resource additions (`0.1172 MiB`, `xy` 2-CNOT `2.220e-16`, `heavy_hex_like` `<= 3` across `n=1..14`, `0` future stub bytes), and caught `N-1` (`MEDIUM`, `VQEResult` field list typo in `R2-D1` parenthetical) and `N-2` (`LOW`, unlisted `spec.n_one_qubit()` method).
- **Draft 3 (2026-12-16):** Fixed `N-1` (`VQEResult`'s exact `13` non-`spec` fields from V2 §14.8 plus `spec: AnsatzSpec | None = None`) and `N-2` (`sum(op.kind in ("RX","RY","RZ") for op in spec.ops)` matching `circuit_counts`), preserving `Decision: PENDING` for Round-3 verification.
- **Round-3 Independent Verification (`PROCEED`):** Verified Draft 3 fixes (`N-1`, `N-2`, §15/§16) with zero remaining findings.
- **Targeted Revision — Draft 4 (2026-12-16, Pre-Approval Human Review Pass):** Resolved four human-review gaps without starting Phase 5 implementation:
  1. Defined explicit initial-state preparation circuits (`zero`, `hadamard` `[H(q)]`, and exact `{RY, CNOT}` `onehot_prep_ops`), separating `init_*` counts, layer/body counts, and total counts with zero double-counting, explicit preparation routing policy (`init_routing_swaps`), and numerical verification across $m = 1..8$ (`max_diff <= 1.665e-16`) plus `W_3` 2-CNOT infeasibility (`0.87268`).
  2. Unified `NoisyEngineWrapper` and `run_qaoa` on `apply_level1_noise` with complete `(init + body)` 1Q and 2Q counts and explicit analytical tests (`p=0` identity, shared-helper parity, monotonic decay).
  3. Locked human-directed design decisions `D1`–`D5` (dedicated `QAOAResult`, `init_state` + `default.qubit`-only `adam`, synthetic `heavy_hex_like`, complete validation & init accounting, static `instance_factory.py` scope).
  4. Corrected Track-A runtime arithmetic (`27,000 × (0.1–0.3 s)` = `45–135 min` single-worker / `~11–34 min` ideal 4-worker, `smoke` `45–135 s`) and labelled projections explicitly as unmeasured extrapolations. Preserved `Decision: PENDING` awaiting fresh independent audit (`Round 4`) and human approval.
- **Fresh Independent Audit — Draft 4 (`REVISE`):** Verified `onehot_prep_ops` across `m=1..8` (`<= 1.665e-16`), noise consistency (`0.000e+00` at `p=0`), `D1`–`D5`, `45–135 min` arithmetic, and `0`-byte stubs, and identified `M-1` (`MEDIUM`: row-major `grid` contiguous pairs cross row boundaries with `d >= 2`) and `L-1` (`LOW`: explicit `circuit_counts` body key listing and `NoisyEngineWrapper` `qp=None` routed body clarify).
- **Draft 5 (2026-12-16):** Fixed `M-1` (`line 110`: bounded `init_routing_swaps = 0` to `all_to_all`, `line`, `ring`, `heavy_hex_like`, and intra-row `grid` pairs) and `L-1` (explicit dict keys in §3E.3 and `circuit_counts(spec, None, device=device)` in `NoisyEngineWrapper`), preserving `Decision: PENDING`.
- **Fresh Independent Audit — Draft 5 (`PROCEED`):** Verified `M-1` & `L-1` with `0` remaining findings.
- **Routing Correction — Draft 6 (2026-12-16):** Formally specified **Policy A (Dynamic Logical-to-Physical Mapping)** across preparation, ansatz, QAOA cost, and XY mixer (`route_sequence` with ascending-neighbor BFS lexicographical shortest-path tie-breaking, immediate `pi`/`inv_pi` updates per SWAP, `3` physical CNOTs/SWAP, unpermuted measurement mapping, exact physical `n_2q`/`depth` counts, reconciliation of V2 §14.7's stale static formula, updated `3-qubit xy` [`routing_swaps=3, n_2q=24`] & `E_J=[(0,1),(0,2)]` [`routing_swaps=1`] traces verified to `max_sv_diff = 0.0`, and all 8 required Gate 5 routing/unitary-equivalence tests in §10 #12). Preserved `Decision: PENDING` awaiting fresh independent audit and human approval.
