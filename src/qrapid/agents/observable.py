"""Observable-only agent state structures (§6.1, §14.9, §14.14).

CRITICAL INFORMATION-AVAILABILITY RULE:
ObservableState is the SOLE input accepted by ppo_observation().
No hidden backend truth, external backlog, oracle objective, exact statevector
quantities, or surrogate predictions may exist on these types.
"""

from __future__ import annotations

from dataclasses import dataclass

from qrapid.core.types import SolverTelemetry


@dataclass(frozen=True)
class BackendObs:
    """Monitor-observable view of a single backend (§14.9, §14.14)."""

    free_slots_frac: float
    f_ref_est: float
    f_sigma: float
    available: bool
    queue_est: float
    queue_sigma: float
    price_est: float
    exec_ref: float
    energy_ref: float
    provisioned: bool


@dataclass(frozen=True)
class WorkloadObs:
    """Observable queue aggregate features (§6.2, §14.14)."""

    queue_len: int
    mean_n_qubits: float
    mean_slack: float
    mean_budget: float
    mean_f_min: float
    mean_priority: float
    arrival_rate_ema: float
    urgent_fraction: float


@dataclass(frozen=True)
class ContextObs:
    """Observable episode context features (§6.2, §14.14)."""

    t_frac: float
    price_trend: float
    backlog_age: float
    sla_viol_ema: float
    util_ema: float
    deferral_ema: float


@dataclass(frozen=True)
class ObservableState:
    """The ONLY input accepted by ppo_observation() (§6.1, §14.9)."""

    backends: list[BackendObs]
    workload: WorkloadObs
    context: ContextObs
    telemetry: SolverTelemetry
