"""Workload generator for QaaS jobs across scenario families (§7.3, §14.14)."""

from __future__ import annotations

import math

import numpy as np

from qrapid.core.types import BackendSpec, Job, ScenarioConfig

# Decreasing weights for n_qubits in {2..10} (90% of jobs)
_SMALL_QUBIT_VALS = np.arange(2, 11, dtype=np.int64)
_SMALL_QUBIT_PROBS = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=np.float64)
_SMALL_QUBIT_PROBS /= _SMALL_QUBIT_PROBS.sum()
_LARGE_QUBIT_VALS = np.arange(11, 21, dtype=np.int64)


def _median_compatible_cost(
    n_qubits: int,
    depth: int,
    shots: int,
    classical_ok: bool,
    catalog: list[BackendSpec] | None,
) -> float:
    if not catalog:
        return float(shots) * 0.01 * (1.0 + depth / 200.0)
    costs: list[float] = []
    for spec in catalog:
        if n_qubits > spec.n_qubits:
            continue
        if spec.max_depth is not None and depth > spec.max_depth:
            continue
        if spec.kind == "classical" and not (classical_ok and n_qubits <= 12):
            continue
        exec_s = float(shots) * spec.t_shot_s * (1.0 + float(depth) / 200.0)
        costs.append(exec_s * spec.price_per_s)
    if not costs:
        # Fallback to lowest-priced QPU/sim scale if no backend can serve directly
        return float(shots) * 0.01 * (1.0 + depth / 200.0)
    return float(np.median(costs))


class WorkloadGenerator:
    """Deterministic Poisson/modulated job arrival generator (§7.3)."""

    def __init__(
        self,
        scenario: ScenarioConfig,
        rng: np.random.Generator,
        catalog: list[BackendSpec] | None = None,
        next_job_id: int = 0,
    ) -> None:
        self.scenario = scenario
        self.rng = rng
        self.catalog = catalog
        self._next_job_id = int(next_job_id)

    def _arrival_rate(self, tick: int) -> float:
        params = self.scenario.params
        base = float(params.get("arrival_rate_base", 1.5)) * float(params.get("arrival_scale", 1.0))
        if self.scenario.family in ("burst", "mixed"):
            b_start = int(params.get("burst_start", -1))
            b_len = int(params.get("burst_len", 0))
            if b_start <= tick < b_start + b_len:
                base *= float(params.get("burst_mult", 3.0))
        return max(0.0, base)

    def _sample_single_job(self, tick: int) -> Job:
        job_id = self._next_job_id
        self._next_job_id += 1

        mix = self.scenario.job_mix
        params = self.scenario.params

        # n_qubits: 90% in {2..10} decreasing, 10% in {11..20}
        large_prob = float(mix.get("large_qubit_prob", 0.10))
        if self.rng.random() < large_prob:
            n_qubits = int(self.rng.choice(_LARGE_QUBIT_VALS))
        else:
            n_qubits = int(self.rng.choice(_SMALL_QUBIT_VALS, p=_SMALL_QUBIT_PROBS))
        n_max = int(mix.get("n_qubits_max", 20))
        n_qubits = min(n_qubits, n_max)

        # depth ~ LogNormal clipped to [10, 300]
        d_lo, d_hi = mix.get("depth_clip", [10, 300])
        depth_med = float(mix.get("depth_median", 50.0))
        depth_sig = float(mix.get("depth_sigma", 0.55))
        depth = int(np.clip(round(math.exp(self.rng.normal(math.log(depth_med), depth_sig))), d_lo, d_hi))

        # f2q ~ U(0.2, 0.5)
        f2q = float(self.rng.uniform(0.2, 0.5))
        n_2q = int(round(f2q * depth * n_qubits / 2.0))
        n_1q = int(max(0, depth * n_qubits - 2 * n_2q))

        # shots log-uniform on [2000, 20000]
        s_lo, s_hi = mix.get("shots_range", [2000, 20000])
        shots = int(round(math.exp(self.rng.uniform(math.log(float(s_lo)), math.log(float(s_hi))))))

        # deadline slack ~ LogNormal(median 20 ticks, sigma 0.6) clipped to [4, 80]
        sl_lo, sl_hi = mix.get("slack_clip", [4, 80])
        sl_med = float(mix.get("slack_median_ticks", 20.0))
        sl_sig = float(mix.get("slack_sigma", 0.6))
        if self.scenario.family == "mixed":
            tight_frac = float(params.get("tight_deadline_frac", 0.30))
            if self.rng.random() < tight_frac:
                sl_med = min(sl_med, 8.0)
                sl_hi = min(sl_hi, 16)
        slack_ticks = int(np.clip(round(math.exp(self.rng.normal(math.log(sl_med), sl_sig))), sl_lo, sl_hi))
        deadline_tick = int(tick + slack_ticks)

        # classical_ok with prob 0.3 if n <= 8
        c_prob = float(mix.get("classical_ok_prob", 0.30))
        classical_ok = bool(n_qubits <= 8 and self.rng.random() < c_prob)

        # budget = (1 + U(0.2, 1.5)) * median-priced compatible cost
        ref_cost = _median_compatible_cost(n_qubits, depth, shots, classical_ok, self.catalog)
        budget_mult = 1.0 + float(self.rng.uniform(0.2, 1.5))
        if self.scenario.family == "mixed" and self.rng.random() < 0.25:
            # Lognormal tight-ish budget mix in mixed scenario
            budget_mult = max(1.05, float(math.exp(self.rng.normal(math.log(1.6), 0.35))))
        budget = float(budget_mult * ref_cost)

        # min_fidelity ~ clip(N(0.65, 0.12), 0.50, 0.92)
        f_mean = float(mix.get("f_min_mean", 0.65))
        f_std = float(mix.get("f_min_std", 0.12))
        f_lo, f_hi = mix.get("f_min_clip", [0.50, 0.92])
        min_fidelity = float(np.clip(self.rng.normal(f_mean, f_std), f_lo, f_hi))

        # priority ~ {1: 0.5, 2: 0.3, 3: 0.2}
        if self.scenario.family == "mixed":
            p3 = float(params.get("priority3_frac", 0.20))
            p_probs = [(1.0 - p3) * 0.625, (1.0 - p3) * 0.375, p3]
        else:
            p_probs = [0.5, 0.3, 0.2]
        priority = int(self.rng.choice([1, 2, 3], p=p_probs))

        return Job(
            job_id=job_id,
            arrival_tick=int(tick),
            n_qubits=n_qubits,
            depth=depth,
            n_1q=n_1q,
            n_2q=n_2q,
            shots=shots,
            deadline_tick=deadline_tick,
            budget=budget,
            min_fidelity=min_fidelity,
            priority=priority,
            classical_ok=classical_ok,
        )

    def sample_jobs(self, tick: int) -> list[Job]:
        """Sample Job arrivals at integer tick."""
        lam = self._arrival_rate(tick)
        n_arr = int(self.rng.poisson(lam)) if lam > 0.0 else 0
        return [self._sample_single_job(tick) for _ in range(n_arr)]
