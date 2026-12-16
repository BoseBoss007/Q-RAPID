"""Static Track-A instance generator with disjoint split seed streams (D5, §16.2)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import yaml

from qrapid.allocation.feasibility import plan_capacity_encoding
from qrapid.core.config import PenaltyConfig
from qrapid.core.constants import QUBIT_CAP_HARD
from qrapid.core.errors import ContractError
from qrapid.core.seeding import derive_seed, make_rng
from qrapid.core.types import AllocationInstance, Job, OptionEstimate
from qrapid.quantum.ansatz import OptimizerDeviceSpec
from qrapid.quantum.qubo import QuboBuilder, QuboProblem

TrackAClass = Literal["A1_tiny", "A2_small", "A3_max", "A4_slack", "A5_tight"]
TrackASplit = Literal["train", "val", "test", "ood_topology"]

TRACK_A_CLASSES: tuple[TrackAClass, ...] = (
    "A1_tiny",
    "A2_small",
    "A3_max",
    "A4_slack",
    "A5_tight",
)

_SPLIT_OFFSETS: dict[str, int] = {
    "train": 100_000,
    "val": 200_000,
    "test": 300_000,
    "ood_topology": 400_000,
}

_LOCKED_TRACK_A_SPLITS: frozenset[str] = frozenset({"test", "ood_topology"})


def _make_option(
    *,
    backend_idx: int,
    q_i: int,
    n_qubits_job: int,
    rng: np.random.Generator,
    tight: bool = False,
) -> tuple[OptionEstimate, float]:
    exec_ticks = float(rng.uniform(0.8, 3.2))
    wait_ticks = float(rng.uniform(0.5, 4.0) if tight else rng.uniform(0.0, 2.0))
    fid = float(np.clip(rng.uniform(0.72, 0.98) - 0.01 * max(0, n_qubits_job - 4), 0.55, 0.99))
    client_cost = float(rng.uniform(1.0, 5.0) * (0.6 + 0.2 * q_i))
    op_cost = float(client_cost * rng.uniform(0.35, 0.65))
    energy = float(exec_ticks * rng.uniform(4.0, 12.0))
    p_late = float(np.clip(rng.uniform(0.01, 0.14), 0.0, 0.24))
    p_fid = float(np.clip(1.0 - fid, 0.01, 0.18))
    p_budget = float(rng.uniform(0.0, 0.05))
    p_viol = float(np.clip(max(p_late, p_fid, p_budget), 0.0, 0.24))
    raw_cost = float(
        0.25 * (client_cost / 10.0)
        + 0.25 * ((exec_ticks + wait_ticks) / 10.0)
        + 0.25 * (1.0 - fid)
        + 0.25 * p_viol
    )
    opt = OptionEstimate(
        backend_idx=int(backend_idx),
        exec_ticks=exec_ticks,
        exec_sigma_ticks=0.15 * exec_ticks,
        wait_ticks=wait_ticks,
        completion_tick=wait_ticks + exec_ticks,
        completion_sigma=0.2 * exec_ticks,
        client_cost=client_cost,
        energy=energy,
        est_fidelity=fid,
        fid_sigma=0.02,
        p_late=p_late,
        p_fid=p_fid,
        p_budget=p_budget,
        p_viol=p_viol,
        op_cost=op_cost,
        provider_profit=float(client_cost - op_cost),
        free_slots_after=1,
    )
    return opt, raw_cost


def _build_class_spec(inst_class: TrackAClass, rng: np.random.Generator) -> dict[str, Any]:
    if inst_class == "A1_tiny":
        # n = 3 jobs * (2 options + 1 DEFER) = 9 qubits, pairwise exact (cap=1, dem=1)
        return {
            "n_backends": 2,
            "capacity": [1, 1],
            "job_demands": [1, 1, 1],
            "opt_backends": [(0, 1), (0, 1), (0, 1)],
            "global_budget": None,
            "allow_defer": True,
            "tight": False,
        }
    if inst_class == "A2_small":
        # n = 3 jobs * (3 opts + 1 DEFER) = 12 qubits, pairwise exact (cap=1, dem=1)
        return {
            "n_backends": 3,
            "capacity": [1, 1, 1],
            "job_demands": [1, 1, 1],
            "opt_backends": [(0, 1, 2), (0, 1, 2), (0, 1, 2)],
            "global_budget": float(rng.uniform(9.0, 15.0)),
            "allow_defer": True,
            "tight": False,
        }
    if inst_class == "A3_max":
        # Exact n = 14 qubits without slack: 2 jobs * (3 opts+DEFER=4) + 2 jobs * (2 opts+DEFER=3) = 14
        return {
            "n_backends": 4,
            "capacity": [1, 1, 1, 1],
            "job_demands": [1, 1, 1, 1],
            "opt_backends": [(0, 1, 2), (0, 1, 2), (2, 3), (2, 3)],
            "global_budget": float(rng.uniform(11.0, 18.0)),
            "allow_defer": True,
            "tight": False,
        }
    if inst_class == "A4_slack":
        # Backend 0 has capacity 5 (demands 2 -> 3 slack bits); Backend 1 has capacity 2 (pairwise exact) => 9 + 3 = 12 qubits
        return {
            "n_backends": 2,
            "capacity": [5, 2],
            "job_demands": [2, 2, 2],
            "opt_backends": [(0, 1), (0, 1), (0, 1)],
            "global_budget": None,
            "allow_defer": True,
            "tight": False,
        }
    if inst_class == "A5_tight":
        # Tight capacity (cap=[1, 1], 4 jobs => >=2 jobs must DEFER)
        return {
            "n_backends": 2,
            "capacity": [1, 1],
            "job_demands": [1, 1, 1, 1],
            "opt_backends": [(0, 1), (0, 1), (0, 1), (0, 1)],
            "global_budget": float(rng.uniform(5.0, 8.5)),
            "allow_defer": True,
            "tight": True,
        }
    raise ContractError(f"Unknown Track-A class: {inst_class!r}")


def generate_track_a_instance(
    inst_class: TrackAClass,
    split: TrackASplit,
    idx: int,
    base_seed: int = 0,
    *,
    final_unlocked: bool = False,
    penalties: PenaltyConfig | None = None,
) -> tuple[AllocationInstance, QuboProblem]:
    """Generate one deterministic static Track-A instance & compiled QuboProblem (D5, §16.2)."""
    if inst_class not in TRACK_A_CLASSES:
        raise ContractError(f"Unknown Track-A class: {inst_class!r}")
    if split not in _SPLIT_OFFSETS:
        raise ContractError(f"Unknown Track-A split: {split!r}")
    if split in _LOCKED_TRACK_A_SPLITS and not final_unlocked:
        raise ContractError(f"Track-A split {split!r} is locked; pass final_unlocked=True (--final) to read it.")
    if isinstance(idx, bool) or idx < 0:
        raise ContractError(f"idx must be non-negative int, got {idx!r}")

    offset = _SPLIT_OFFSETS[split]
    inst_seed = derive_seed(int(base_seed), "track_a", split, offset, inst_class, int(idx))
    rng = make_rng(inst_seed)
    spec = _build_class_spec(inst_class, rng)

    n_backends = int(spec["n_backends"])
    capacity = np.asarray(spec["capacity"], dtype=np.int64)
    dem_list = [int(d) for d in spec["job_demands"]]
    demand = np.asarray(dem_list, dtype=np.int64)

    jobs: list[Job] = []
    options: list[list[OptionEstimate]] = []
    raw_cost: list[list[float]] = []
    defer_cost: list[float] = []

    for i, b_choices in enumerate(spec["opt_backends"]):
        n_q_job = int(rng.integers(3, 9))
        q_i = dem_list[i]
        jobs.append(
            Job(
                job_id=int(i),
                arrival_tick=0,
                n_qubits=n_q_job,
                depth=int(rng.integers(10, 40)),
                n_1q=20,
                n_2q=10,
                shots=1024,
                deadline_tick=int(rng.integers(10, 30)),
                budget=10.0,
                min_fidelity=0.75,
                priority=int(rng.integers(1, 4)),
                classical_ok=False,
            )
        )
        job_opts: list[OptionEstimate] = []
        job_costs: list[float] = []
        for b_idx in b_choices:
            opt, rc = _make_option(
                backend_idx=int(b_idx),
                q_i=q_i,
                n_qubits_job=n_q_job,
                rng=rng,
                tight=bool(spec["tight"]),
            )
            job_opts.append(opt)
            job_costs.append(rc)
        options.append(job_opts)
        raw_cost.append(job_costs)
        # Defer cost moderately above typical executed option so feasible allocations prefer execution over defer
        defer_cost.append(float(rng.uniform(0.75, 1.35) + min(job_costs)))

    inst = AllocationInstance(
        jobs=jobs,
        backend_idx=list(range(n_backends)),
        options=options,
        raw_cost=raw_cost,
        defer_cost=defer_cost,
        capacity=capacity,
        demand=demand,
        global_budget=spec["global_budget"],
        now_tick=0,
        allow_defer=bool(spec["allow_defer"]),
        meta={
            "class": inst_class,
            "split": split,
            "idx": int(idx),
            "seed": int(inst_seed),
            "instance_id": f"{split}_{inst_class}_{idx:04d}",
        },
    )

    p_cfg = penalties if penalties is not None else PenaltyConfig(capacity_mode="auto", tune=False)
    qp = QuboBuilder(p_cfg, qubit_cap=QUBIT_CAP_HARD).build(inst)

    if inst_class == "A4_slack":
        modes = qp.penalties.get("capacity_mode_by_backend", {})
        if not any(m == "slack" for m in modes.values()):
            plan_capacity_encoding(inst.options, inst.capacity, inst.demand, backend_idx=inst.backend_idx)
            raise ContractError("Internal Track-A A4_slack invariant violated: expected slack encoding")

    return inst, qp


def generate_track_a_suite(
    *,
    classes: Sequence[TrackAClass] = TRACK_A_CLASSES,
    split: TrackASplit = "val",
    instances_per_class: int = 10,
    base_seed: int = 0,
    final_unlocked: bool = False,
    penalties: PenaltyConfig | None = None,
) -> list[tuple[TrackAClass, int, AllocationInstance, QuboProblem]]:
    """Generate deterministic Track-A suite across requested classes and split."""
    n_per = int(instances_per_class)
    if n_per < 1:
        raise ContractError(f"instances_per_class must be >= 1, got {n_per}")
    suite: list[tuple[TrackAClass, int, AllocationInstance, QuboProblem]] = []
    for cls in classes:
        for idx in range(n_per):
            inst, qp = generate_track_a_instance(
                cls,
                split,
                idx,
                base_seed=base_seed,
                final_unlocked=final_unlocked,
                penalties=penalties,
            )
            suite.append((cls, idx, inst, qp))
    return suite


def sample_optimizer_device(
    rng: np.random.Generator,
    *,
    split: str = "train",
    noise_level: Literal[0, 1] = 0,
    repo_root: Path | None = None,
) -> OptimizerDeviceSpec:
    """Sample an OptimizerDeviceSpec from configs/optimizer_devices.yaml preserving train/OOD split boundaries."""
    root = repo_root or Path(__file__).resolve().parents[3]
    cfg_raw = yaml.safe_load((root / "configs" / "optimizer_devices.yaml").read_text(encoding="utf-8"))
    section = cfg_raw["held_out_ood"] if split == "ood_topology" else cfg_raw["train"]
    topologies = list(section["topologies"])
    p2q_vals = [float(x) for x in section["p2q_values"]]
    p1q_ratio = float(section["p1q_ratio"])
    p_ro = float(section["p_ro_default"]) if noise_level > 0 else 0.0
    topo = str(topologies[int(rng.integers(0, len(topologies)))])
    p2q = p2q_vals[int(rng.integers(0, len(p2q_vals)))] if noise_level > 0 else 0.0
    p1q = p2q * p1q_ratio if noise_level > 0 else 0.0
    return OptimizerDeviceSpec(
        topology=topo,  # type: ignore[arg-type]
        p1q=p1q,
        p2q=p2q,
        p_ro=p_ro,
        native_2q=str(section["native_2q"]),  # type: ignore[arg-type]
        noise_level=noise_level,
        provenance=str(section.get("provenance", "synthetic")),
    )
