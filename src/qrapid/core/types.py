"""Binding domain types and auxiliary data structures for Q-RAPID (§14.2, §14.14)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

BackendKind = Literal["qpu", "sim", "classical"]
Topology = Literal["all_to_all", "line", "ring", "grid", "heavy_hex_like"]
DEFER: int = -1


@dataclass(frozen=True)
class FeedbackMask:
    """Controls execution/monitor feedback visibility (§6.2, §14.14)."""

    monitor: bool = True
    outcomes: bool = True
    telemetry: bool = True


@dataclass(frozen=True)
class ChanceConfig:
    """Uncertainty-aware chance constraint thresholds (§5.2, §14.14)."""

    enabled: bool = True
    tau_late: float = 0.25
    tau_fid: float = 0.25
    tau_budget: float = 0.25


@dataclass
class SolverTelemetry:
    """Observable solver telemetry EMAs updated after every round (§6.2, §14.14)."""

    fallback_rate_ema: float
    p_alloc_feas_ema: float
    opt_latency_ema_ticks: float
    gap_vs_greedy_ema: float
    last_route: int
    last_budget: int


@dataclass
class ShotStats:
    """Shot-estimated quantities for DDQN observation/reward (§6.1, §14.14)."""

    e_norm_est: float
    e_norm_best_est: float
    p_feas_est: float
    entropy_est: float
    best_feasible_objective: float | None
    shots_used: int


@dataclass
class BudgetUse:
    """Current evaluation and wall-clock budget usage (§14.14)."""

    evals_used: int
    max_evals: int
    wall_used_s: float
    limit_s: float


@dataclass
class ResourceDelta:
    """Per-step circuit resource increments for DDQN reward (§6.3, §14.14)."""

    d_depth: int
    d_n2q: int
    d_evals: int


@dataclass
class ExecutionRecord:
    """Realised outcome of a single executed job (§14.14)."""

    job_id: int
    backend_idx: int
    start_tick: float
    end_tick: float
    client_cost: float
    realised_fidelity: float
    violated: bool
    cause: Literal["none", "late", "fidelity", "budget"]


@dataclass
class RewardConfig:
    """PPO joint reward weights and scaling (§5.5, §14.14)."""

    w_c: float
    w_l: float
    w_s: float
    w_q: float
    w_p: float
    w_u: float
    w_e: float
    w_o: float
    lam: float = 0.5
    clip: float = 10.0
    profit_scale: float = 1.0
    profit_clip: float = 5.0


@dataclass
class DDQNRewardConfig:
    """DDQN step and terminal reward weights (§6.3, §14.14)."""

    w1: float
    w2: float
    w3: float
    w4: float
    w5: float
    w6: float
    w_T: float
    w_F: float


@dataclass
class DDQNConfig:
    """DDQN agent hyperparameters (§6.3, §14.14)."""

    hidden: tuple[int, ...]
    lr: float
    gamma: float
    replay: int
    batch: int
    target_sync: int
    eps_start: float
    eps_end: float
    eps_frac: float
    ev_step: int = 6


@dataclass
class PPOConfig:
    """PPO agent hyperparameters (§6.2, §14.14)."""

    net_arch: dict[str, Any]
    n_steps: int
    batch_size: int
    n_epochs: int
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    lr: float
    total_timesteps: int


@dataclass
class ScenarioConfig:
    """Scenario configuration draw (§7.3, §14.14)."""

    family: str
    params: dict[str, Any]
    job_mix: dict[str, Any]
    horizon_ticks: int = 120
    config_id: str = ""


class ExperienceSink(Protocol):
    """Protocol for logging episode transitions and round solutions."""

    def append(self, record: dict[str, Any]) -> None: ...


@dataclass
class Prediction:
    """Uncertainty-aware surrogate prediction (§14.10, §14.14)."""

    p_feas: float
    p_feas_epistemic_std: float
    gap_mu: float
    gap_aleatoric_var: float
    gap_epistemic_var: float
    lat_mu: float
    lat_var: float


@dataclass(frozen=True)
class SystemSpec:
    """Specification of an orchestration system S1–S7 or baseline variant (§10.4, §14.14)."""

    name: str
    orchestrator: Literal["heuristic", "ppo", "ppo_masked"]
    route_forced: Literal["classical", "quantum_first"] | None = None
    controller_mode: Literal["fixed_hea", "fixed_hea_onehot", "ddqn", "e1_warm"] | None = None
    budget_level_fixed: int | None = None
    feedback: bool = True
    quality_guard_tau: float | None = None
    ppo_checkpoint: str | None = None
    ddqn_checkpoint: str | None = None


@dataclass(frozen=True)
class Job:
    """Immutable QaaS job specification (§7.1, §14.2)."""

    job_id: int
    arrival_tick: int
    n_qubits: int
    depth: int
    n_1q: int
    n_2q: int
    shots: int
    deadline_tick: int
    budget: float
    min_fidelity: float
    priority: int
    classical_ok: bool


@dataclass(frozen=True)
class BackendSpec:
    """Static backend specification with provenance labels (§7.2, §8.1, §14.2)."""

    name: str
    kind: BackendKind
    n_qubits: int
    slots: int
    topology: Topology
    native_2q: Literal["cz", "ecr", "cx", "none"]
    p1q: float
    p2q: float
    p_ro: float
    max_depth: int | None
    t_shot_s: float
    price_per_s: float
    energy_per_s: float
    op_cost_per_s: float
    prov_cost_per_tick: float
    recal_period_ticks: int
    drift_theta: float
    drift_sigma: float
    exec_sigma: float
    queue_sigma_obs: float
    ext_load_rate: float
    ext_dur_mean: float
    mtbf_ticks: float | None
    mttr_ticks: float | None
    provenance: dict[str, str]


@dataclass
class BackendState:
    """Dynamic backend state including hidden truth; never exposed directly to agents (§14.2)."""

    spec: BackendSpec
    p1q_true: float
    p2q_true: float
    p_ro_true: float
    available: bool
    price_mult: float
    provisioned: bool
    slot_free_at: list[float]
    ext_backlog_ticks: float
    p1q_est: float
    p2q_est: float
    p_ro_est: float
    err_rel_sigma: float
    queue_est_ticks: float
    queue_sigma_ticks: float
    price_est: float


@dataclass
class OptionEstimate:
    """Planning estimate for one eligible (job, backend) option (§5.2, §14.2)."""

    backend_idx: int
    exec_ticks: float
    exec_sigma_ticks: float
    wait_ticks: float
    completion_tick: float
    completion_sigma: float
    client_cost: float
    energy: float
    est_fidelity: float
    fid_sigma: float
    p_late: float
    p_fid: float
    p_budget: float
    p_viol: float
    op_cost: float
    provider_profit: float
    free_slots_after: int


@dataclass
class AllocationInstance:
    """Windowed allocation optimisation instance (§14.2)."""

    jobs: list[Job]
    backend_idx: list[int]
    options: list[list[OptionEstimate]]
    raw_cost: list[list[float]]
    defer_cost: list[float]
    capacity: np.ndarray
    demand: np.ndarray
    global_budget: float | None
    now_tick: int
    allow_defer: bool
    meta: dict[str, Any]


@dataclass
class Allocation:
    """Job-to-option assignment vector for a window (§14.2)."""

    assign: list[int]
    feasible: bool
    objective: float


@dataclass
class RoundSolution:
    """Complete record of one layer-B allocation solve round (§14.2)."""

    allocation: Allocation
    solver_used: Literal["vqe", "cpsat", "greedy", "defer_all"]
    solver_mode: Literal["real", "surrogate"]
    fallback_reason: str
    n_qubits: int
    budget_level: int
    n_circuit_evals: int
    n_1q: int
    n_2q: int
    depth: int
    p_alloc_feas: float | None
    p_qubo_consistent: float | None
    quantum_candidate_feasible: bool | None
    quantum_candidate_objective: float | None
    greedy_objective: float | None
    oracle_objective: float | None
    modelled_latency_s: float
    laptop_wall_s: dict[str, float]
    telemetry: SolverTelemetry


@dataclass
class E3Metrics:
    """Evaluation metrics for Extension E3 (Pareto/AASF/Nash) (§11.3, §14.14)."""

    hypervolume: float
    nash_product: float
    provider_profit: float
    viol_rate: float
    client_cost_net: float
    latency_norm: float
    utilisation: float
    jain_fairness: float
    solver_calls: int
    used_fallback: bool


@dataclass
class AdaptivityRow:
    """Result row for RQ5 noise/connectivity adaptivity experiment (§16.6, §14.14)."""

    topology: str
    p2q: float
    controller: str
    n_entanglers: int
    n_2q: int
    depth: int
    entangler_density: float
    init_choice: str
    mask_limited_frac: float
    p_alloc_feas: float
    norm_gap: float
