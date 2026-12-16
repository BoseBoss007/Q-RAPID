"""Reproducible Phase 3 empirical probe for slack-mode traps and unencoded global_budget (§9.4, docs/FINDINGS.md).

Run from repo root:
    PYTHONPATH=src .venv/bin/python scripts/probe_phase3_slack_traps.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qrapid.allocation import plan_capacity_encoding, qubit_count  # noqa: E402
from qrapid.core.config import PenaltyConfig  # noqa: E402
from qrapid.core.constants import MAX_ELIGIBLE_PER_JOB  # noqa: E402
from qrapid.core.seeding import make_rng  # noqa: E402
from qrapid.core.types import AllocationInstance, Job, OptionEstimate  # noqa: E402
from qrapid.quantum import QuboBuilder, brute_force_oracle, tune_penalties  # noqa: E402


def _dummy_job(job_id: int) -> Job:
    n_qubits, depth = 4, 40
    n_2q = int(round(0.35 * depth * n_qubits / 2.0))
    n_1q = max(0, depth * n_qubits - 2 * n_2q)
    return Job(
        job_id=job_id,
        arrival_tick=0,
        n_qubits=n_qubits,
        depth=depth,
        n_1q=n_1q,
        n_2q=n_2q,
        shots=2000,
        deadline_tick=20,
        budget=100.0,
        min_fidelity=0.55,
        priority=1,
        classical_ok=True,
    )


def _dummy_option(backend_idx: int, *, client_cost: float) -> OptionEstimate:
    return OptionEstimate(
        backend_idx=backend_idx,
        exec_ticks=2.0,
        exec_sigma_ticks=0.2,
        wait_ticks=1.0,
        completion_tick=4.0,
        completion_sigma=0.25,
        client_cost=client_cost,
        energy=25.0,
        est_fidelity=0.9,
        fid_sigma=0.01,
        p_late=0.01,
        p_fid=0.01,
        p_budget=0.0,
        p_viol=0.02,
        op_cost=client_cost - 4.0,
        provider_profit=4.0,
        free_slots_after=0,
    )


def _random_instance(rng: np.random.Generator, *, with_global_budget: bool = False) -> AllocationInstance:
    n_jobs = int(rng.integers(1, 4))
    n_b = int(rng.integers(1, 3))
    backend_idx = list(range(n_b))
    capacity = rng.integers(1, 4, size=n_b, dtype=np.int64)
    demand = rng.integers(1, 3, size=n_jobs, dtype=np.int64)
    jobs: list[Job] = []
    options: list[list[OptionEstimate]] = []
    raw_cost: list[list[float]] = []
    defer_cost: list[float] = []

    for i in range(n_jobs):
        jobs.append(_dummy_job(i))
        mask = rng.random(n_b) < 0.8
        if not mask.any():
            mask[int(rng.integers(0, n_b))] = True
        b_choices = [j for j in range(n_b) if mask[j]][:MAX_ELIGIBLE_PER_JOB]
        opts_i = [_dummy_option(j, client_cost=float(rng.uniform(2.0, 20.0))) for j in b_choices]
        options.append(opts_i)
        raw_cost.append([float(rng.uniform(-0.2, 2.0)) for _ in opts_i])
        defer_cost.append(float(rng.uniform(1.0, 2.0)))

    global_budget = float(rng.uniform(5.0, 25.0)) if with_global_budget else None
    return AllocationInstance(
        jobs=jobs,
        backend_idx=backend_idx,
        options=options,
        raw_cost=raw_cost,
        defer_cost=defer_cost,
        capacity=capacity,
        demand=demand,
        global_budget=global_budget,
        now_tick=0,
        allow_defer=True,
        meta={},
    )


def run_probes() -> None:
    """Execute seed=707 (500 slack instances) and seed=808 (200 global_budget slack instances)."""
    rng = make_rng(707)
    insts_slack: list[AllocationInstance] = []
    while len(insts_slack) < 500:
        inst = _random_instance(rng, with_global_budget=False)
        if qubit_count(inst.options, inst.capacity, inst.demand, inst.allow_defer, backend_idx=inst.backend_idx, capacity_mode="slack") > 12:
            continue
        enc = plan_capacity_encoding(inst.options, inst.capacity, inst.demand, backend_idx=inst.backend_idx, capacity_mode="slack")
        if "slack" in enc.values():
            insts_slack.append(inst)

    for kap in (1.0, 1.5, 2.0, 4.0, 8.0):
        builder = QuboBuilder(PenaltyConfig(kappa_A=kap, kappa_B=kap, capacity_mode="slack"), qubit_cap=12)
        fail_global = 0
        strict_trap_insts = 0
        plateau_insts = 0
        total_traps = 0
        for inst in insts_slack:
            qp = builder.build(inst)
            e = qp.energies()
            feas = qp.feasible_mask()
            obj = qp.objective_vector()
            _, bf_obj, e_min = brute_force_oracle(qp)
            min_mask = e <= e_min + 1e-12
            if not (np.all(feas[min_mask]) and np.all(np.abs(obj[min_mask] - bf_obj) <= 1e-9)):
                fail_global += 1
            if kap == 2.0:
                has_strict = False
                has_plat = False
                n = qp.n
                for s in np.where(~feas)[0]:
                    nbrs = [e[s ^ (1 << bit)] for bit in range(n)]
                    es = e[s]
                    if all(en > es + 1e-12 for en in nbrs):
                        has_strict = True
                        total_traps += 1
                    elif all(en >= es - 1e-12 for en in nbrs):
                        has_plat = True
                strict_trap_insts += int(has_strict)
                plateau_insts += int(has_plat)
        print(
            f"kap={kap}: fail_global={fail_global}/500 "
            f"strict_trap_insts={strict_trap_insts} plateau_insts={plateau_insts} "
            f"total_strict_traps={total_traps}"
        )

    rng_gb = make_rng(808)
    b2 = QuboBuilder(PenaltyConfig(kappa_A=2.0, kappa_B=2.0, capacity_mode="slack"), qubit_cap=12)
    gb_checked = 0
    gb_fail = 0
    gb_tuned_ok = 0
    while gb_checked < 200:
        inst = _random_instance(rng_gb, with_global_budget=True)
        if qubit_count(inst.options, inst.capacity, inst.demand, inst.allow_defer, backend_idx=inst.backend_idx, capacity_mode="slack") > 12:
            continue
        gb_checked += 1
        qp = b2.build(inst)
        e = qp.energies()
        feas = qp.feasible_mask()
        if not bool(feas[int(np.argmin(e))]):
            gb_fail += 1
        _, rep = tune_penalties(inst, PenaltyConfig(capacity_mode="slack"), kappa0=2.0, growth=1.5, kappa_max=16.0)
        if rep["tuned"]:
            gb_tuned_ok += 1
    print(f"global_budget slack: checked={gb_checked} fail_at_k2={gb_fail} tuned_recovered={gb_tuned_ok}")


if __name__ == "__main__":
    run_probes()
