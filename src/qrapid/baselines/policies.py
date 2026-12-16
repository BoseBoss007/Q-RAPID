"""Baseline provisioning and orchestration policies (§6.2, §10.1, §10.4, §14.11)."""

from __future__ import annotations

import numpy as np

from qrapid.agents.observable import ObservableState
from qrapid.core.seeding import make_rng
from qrapid.core.types import BackendState, Job, SystemSpec


def _backend_can_serve_job(state: BackendState, job: Job) -> bool:
    spec = state.spec
    if not state.available:
        return False
    if job.n_qubits > spec.n_qubits:
        return False
    if spec.max_depth is not None and job.depth > spec.max_depth:
        return False
    if spec.kind == "classical" and not (job.classical_ok and job.n_qubits <= 12):
        return False
    return True


class FixedProvisioner:
    """Deterministic demand-coverage provisioner (§6.2, §10.1, §14.11)."""

    LEVEL_MULTS: dict[int, float] = {0: 0.8, 1: 1.0, 2: 1.3}

    def __init__(self, level: int = 1) -> None:
        if level not in self.LEVEL_MULTS:
            raise ValueError(f"Provisioning level must be in {{0, 1, 2}}, got {level}")
        self.level = int(level)
        self.mult = self.LEVEL_MULTS[self.level]

    def select(self, backends: list[BackendState], queue: list[Job]) -> np.ndarray:
        """Select active backend boolean mask using observable price estimates and demand slots (§6.2)."""
        m = len(backends)
        active = np.zeros(m, dtype=bool)
        if m == 0:
            return active

        compatible_jobs = [j for j in queue if any(_backend_can_serve_job(b, j) for b in backends)]
        demand_slots = min(8, len(compatible_jobs))  # q_i = 1 per §7.2

        avail_indices = [i for i, b in enumerate(backends) if b.available]
        if not avail_indices:
            return active

        # Sort available backends by ascending observable price_per_s * price_est
        avail_sorted = sorted(
            avail_indices,
            key=lambda i: (backends[i].spec.price_per_s * backends[i].price_est, i),
        )

        # Prefer backends capable of serving at least one queued job
        capable = [
            i for i in avail_sorted if any(_backend_can_serve_job(backends[i], j) for j in compatible_jobs)
        ]
        order = capable if capable else avail_sorted

        covered_slots = 0
        target_slots = self.mult * float(demand_slots)
        for idx in order:
            active[idx] = True
            covered_slots += backends[idx].spec.slots
            if covered_slots >= target_slots and covered_slots >= 1:
                break

        # Guarantee at least one capable backend if any exists
        if capable and not any(active[i] for i in capable):
            active[capable[0]] = True
        elif not np.any(active):
            active[avail_sorted[0]] = True

        return active


class RandomPolicy:
    """Uniformly random baseline PPO action sampler (§10.1, §14.11)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = make_rng(seed)

    def act(self, obs: ObservableState) -> np.ndarray:
        """Sample random MultiDiscrete([3, 4, 3, 3, 2]) action."""
        _ = obs
        return np.array(
            [
                int(self.rng.integers(0, 3)),
                int(self.rng.integers(0, 4)),
                int(self.rng.integers(0, 3)),
                int(self.rng.integers(0, 3)),
                int(self.rng.integers(0, 2)),
            ],
            dtype=np.int64,
        )


class HeuristicOrchestrator:
    """Fixed rule-based layer-A orchestrator for S1/S3/S4 (§10.4, §14.11)."""

    PRESETS: tuple[str, ...] = ("cost_first", "fidelity_first", "latency_first", "balanced")
    POLICIES: tuple[str, ...] = ("fcfs", "edf", "priority_edf")
    ROUTES: tuple[str, ...] = ("classical", "quantum_first")

    def __init__(
        self,
        system: SystemSpec | None = None,
        *,
        prov_level: int = 1,
        preset: str = "balanced",
        policy: str = "edf",
        budget_level: int = 1,
        route: str = "classical",
    ) -> None:
        self.system = system
        if system is not None:
            route = system.route_forced or route
            budget_level = system.budget_level_fixed if system.budget_level_fixed is not None else budget_level
        self.prov_level = int(prov_level)
        self.preset = str(preset)
        self.policy = str(policy)
        self.budget_level = int(budget_level)
        self.route = str(route)
        self.provisioner = FixedProvisioner(level=self.prov_level)

    def decide(self, obs: ObservableState) -> tuple[int, str, str, int, str]:
        """Return fixed orchestration decision tuple given ObservableState only."""
        _ = obs
        return (self.prov_level, self.preset, self.policy, self.budget_level, self.route)

    def select_provisioning(self, backends: list[BackendState], queue: list[Job]) -> np.ndarray:
        """Apply FixedProvisioner to select active backends."""
        return self.provisioner.select(backends, queue)
