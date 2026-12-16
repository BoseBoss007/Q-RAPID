"""Phase 5 Track-A static solver benchmark harness (§16.2, ADR-0004)."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from qrapid.core.config import Config, config_hash, load_config, save_config_snapshot  # noqa: E402
from qrapid.core.errors import ContractError  # noqa: E402
from qrapid.core.manifest import create_manifest, sha256_bytes  # noqa: E402
from qrapid.core.seeding import derive_seed, make_rng  # noqa: E402
from qrapid.core.types import Allocation, AllocationInstance  # noqa: E402
from qrapid.envs.instance_factory import (  # noqa: E402
    TRACK_A_CLASSES,
    TrackAClass,
    TrackASplit,
    generate_track_a_suite,
)
from qrapid.metrics.collectors import SolverMetrics  # noqa: E402
from qrapid.quantum.ansatz import OptimizerDeviceSpec, device_edges, fixed_hea  # noqa: E402
from qrapid.quantum.qaoa import run_qaoa  # noqa: E402
from qrapid.quantum.qubo import QuboProblem  # noqa: E402
from qrapid.quantum.sampling import best_feasible, rank_candidates  # noqa: E402
from qrapid.quantum.vqe import VQEConfig, build_fast_engine_for_device, run_vqe  # noqa: E402
from qrapid.solvers.cpsat import solve_cpsat  # noqa: E402
from qrapid.solvers.heuristics import brute_force, greedy, local_search, random_sampling  # noqa: E402

TRACK_A_QUANTUM_METHODS: tuple[str, ...] = (
    "vqe_fixed_hea_L2",
    "vqe_fixed_hea_L3",
    "vqe_fixed_hea_onehot_L2",
    "vqe_fixed_hea_onehot_L3",
    "qaoa_p1",
    "qaoa_p2",
    "qaoa_p3",
    "qaoa_xy_p1",
    "qaoa_xy_p2",
)

TRACK_A_CLASSICAL_METHODS: tuple[str, ...] = (
    "greedy",
    "local_search",
    "random_sampling_1x",
    "random_sampling_10x",
    "cpsat_window",
)

ALL_TRACK_A_METHODS: tuple[str, ...] = TRACK_A_CLASSICAL_METHODS + TRACK_A_QUANTUM_METHODS


def _norm_gap(cand_obj: float | None, oracle_obj: float, n_jobs: int, c_max: float) -> float | None:
    if cand_obj is None:
        return None
    denom = max(1e-9, float(max(1, n_jobs)) * max(1.0, float(c_max)))
    return float((float(cand_obj) - float(oracle_obj)) / denom)


def _gap_vs_greedy(cand_obj: float | None, greedy_obj: float, n_jobs: int, c_max: float) -> float | None:
    if cand_obj is None:
        return None
    denom = max(1e-9, float(max(1, n_jobs)) * max(1.0, float(c_max)))
    return float((float(greedy_obj) - float(cand_obj)) / denom)


def _evaluate_method_on_instance(
    method: str,
    inst: AllocationInstance,
    qp: QuboProblem,
    *,
    budget_level: int,
    cfg: Config,
    device: OptimizerDeviceSpec,
    oracle_obj: float,
    greedy_obj: float,
    seed: int,
    inst_class: str,
    inst_idx: int,
    split: str,
    cfg_hash: str,
    git_hash: str,
) -> SolverMetrics:
    budget = cfg.budgets[budget_level]
    n_jobs = len(inst.jobs)
    c_max = float(qp.c_max)
    rng = make_rng(derive_seed(seed, method, inst_class, inst_idx, budget_level, device.topology, device.noise_level))
    timing = cfg.opt_device_timing
    per_eval_s = float(timing.get("shots_per_eval", 1024)) * float(timing.get("t_shot_s", 0.0005)) + float(
        timing.get("t_overhead_s", 0.3)
    )

    if method in ("greedy", "local_search", "random_sampling_1x", "random_sampling_10x", "cpsat_window"):
        t0 = time.perf_counter()
        shots_used = 0
        if method == "greedy":
            alloc: Allocation = greedy(inst)
        elif method == "local_search":
            alloc = local_search(inst, greedy(inst), rng)
        elif method == "random_sampling_1x":
            shots_used = int(budget.shots_final)
            alloc = random_sampling(inst, shots_used, rng)
        elif method == "random_sampling_10x":
            shots_used = 10 * int(budget.shots_final)
            alloc = random_sampling(inst, shots_used, rng)
        else:
            cp_seed = derive_seed(seed, "cpsat", inst_class, inst_idx)
            matched_limit = max(0.25, float(budget.time_limit_s))
            cp_res = solve_cpsat(inst, time_limit_s=matched_limit, num_workers=1, seed=cp_seed)
            alloc = cp_res.allocation if cp_res.allocation is not None else greedy(inst)
        wall_s = float(time.perf_counter() - t0)
        cand_obj = float(alloc.objective) if alloc.feasible else None
        return SolverMetrics(
            n_qubits=int(qp.n),
            budget_level=int(budget_level),
            feasible_found=bool(alloc.feasible),
            norm_gap=_norm_gap(cand_obj, oracle_obj, n_jobs, c_max),
            gap_vs_greedy=_gap_vs_greedy(cand_obj, greedy_obj, n_jobs, c_max),
            p_alloc_feas=1.0 if alloc.feasible else 0.0,
            p_qubo_consistent=None,
            expected_energy_norm=None,
            n_evals=0,
            shots=shots_used,
            depth=0,
            n_1q=0,
            n_2q=0,
            modelled_latency_s=wall_s,
            laptop_wall_s=wall_s,
            fallback_reason="none",
            converged=True,
            timed_out=False,
            extra={
                "method": method,
                "instance_class": inst_class,
                "instance_id": inst.meta.get("instance_id", f"{split}_{inst_class}_{inst_idx:04d}"),
                "seed": int(seed),
                "split": split,
                "topology": device.topology,
                "noise_level": int(device.noise_level),
                "p2q": float(device.p2q),
                "routing_swaps": 0,
                "init_n_1q": 0,
                "init_n_2q": 0,
                "ideal_n_2q": 0,
                "oracle_objective": float(oracle_obj),
                "best_objective": cand_obj,
                "greedy_objective": float(greedy_obj),
                "config_hash": cfg_hash,
                "git_hash": git_hash,
            },
        )

    vqe_cfg = VQEConfig(
        optimizer="cobyla",
        mode="ideal",
        max_evals=int(budget.max_evals),
        shots_final=int(budget.shots_final),
        time_limit_s=float(budget.time_limit_s),
        seed=int(seed),
    )

    t0 = time.perf_counter()
    if method.startswith("vqe_fixed_hea"):
        init_kind: Literal["hadamard", "onehot_w"] = "onehot_w" if "onehot" in method else "hadamard"
        layers = 3 if method.endswith("_L3") else 2
        spec = fixed_hea(qp.n, layers, device_edges(device.topology, qp.n), init=init_kind)
        engine = build_fast_engine_for_device(qp.n, device, qp=qp)
        res = run_vqe(qp, spec, engine, vqe_cfg, rng)
    elif method.startswith("qaoa_xy_"):
        p_layers = int(method.split("_p")[-1])
        res = run_qaoa(qp, p_layers, vqe_cfg, rng, device, mixer="xy")
    elif method.startswith("qaoa_"):
        p_layers = int(method.split("_p")[-1])
        res = run_qaoa(qp, p_layers, vqe_cfg, rng, device, mixer="x")
    else:
        raise ContractError(f"Unknown Track-A method: {method!r}")
    wall_s = float(time.perf_counter() - t0)

    cands = rank_candidates(res.samples, qp, top_k=64)
    q_best = best_feasible(cands)
    cand_obj = float(q_best.objective) if q_best is not None else None
    fb_reason = "none" if q_best is not None else ("vqe_timeout" if res.timed_out else "no_feasible_candidate")

    return SolverMetrics(
        n_qubits=int(qp.n),
        budget_level=int(budget_level),
        feasible_found=q_best is not None,
        norm_gap=_norm_gap(cand_obj, oracle_obj, n_jobs, c_max),
        gap_vs_greedy=_gap_vs_greedy(cand_obj, greedy_obj, n_jobs, c_max),
        p_alloc_feas=float(res.p_alloc_feas),
        p_qubo_consistent=float(res.p_qubo_consistent),
        expected_energy_norm=float(res.best_energy_norm),
        n_evals=int(res.n_evals),
        shots=int(budget.shots_final),
        depth=int(res.counts["depth"]),
        n_1q=int(res.counts["n_1q"]),
        n_2q=int(res.counts["n_2q"]),
        modelled_latency_s=float(res.n_evals) * per_eval_s,
        laptop_wall_s=wall_s,
        fallback_reason=fb_reason,
        converged=bool(res.converged),
        timed_out=bool(res.timed_out),
        extra={
            "method": method,
            "instance_class": inst_class,
            "instance_id": inst.meta.get("instance_id", f"{split}_{inst_class}_{inst_idx:04d}"),
            "seed": int(seed),
            "split": split,
            "topology": device.topology,
            "noise_level": int(device.noise_level),
            "p2q": float(device.p2q),
            "routing_swaps": int(res.counts["routing_swaps"]),
            "init_n_1q": int(res.counts["init_n_1q"]),
            "init_n_2q": int(res.counts["init_n_2q"]),
            "ideal_n_2q": int(res.counts["ideal_n_2q"]),
            "oracle_objective": float(oracle_obj),
            "best_objective": cand_obj,
            "greedy_objective": float(greedy_obj),
            "config_hash": cfg_hash,
            "git_hash": git_hash,
        },
    )


def run_track_a_benchmark(
    *,
    profile: str = "smoke",
    split: TrackASplit = "val",
    classes: Sequence[TrackAClass] = TRACK_A_CLASSES,
    methods: Sequence[str] = ALL_TRACK_A_METHODS,
    budget_levels: Sequence[int] = (1,),
    noise_levels: Sequence[Literal[0, 1]] = (0,),
    topology: str = "ring",
    instances_per_class: int | None = None,
    seed: int = 0,
    final_unlocked: bool = False,
    out_dir: str | Path | None = None,
    repo_root: Path | None = None,
) -> tuple[list[SolverMetrics], Path]:
    """Execute Track-A solver benchmark suite and persist deterministic artifacts (§16.2, ADR-0004)."""
    root = repo_root or _REPO_ROOT
    cfg = load_config(root / "configs" / "default.yaml")
    prof_raw = yaml.safe_load((root / "configs" / "profiles" / f"{profile}.yaml").read_text(encoding="utf-8"))
    n_per = (
        int(instances_per_class)
        if instances_per_class is not None
        else int(prof_raw.get("track_a_instances_per_class", prof_raw.get("track_a_per_class", 10)))
    )

    suite = generate_track_a_suite(
        classes=classes,
        split=split,
        instances_per_class=n_per,
        base_seed=seed,
        final_unlocked=final_unlocked,
        penalties=cfg.penalties,
    )

    out_path = Path(out_dir) if out_dir is not None else (root / "results" / f"track_a_{profile}_seed{seed}")
    out_path.mkdir(parents=True, exist_ok=True)
    cfg_hash = save_config_snapshot(cfg, out_path / "config_snapshot.yaml")

    manifest_stub = create_manifest(
        agent="track_a_fixed",
        system="TrackA",
        run_id=out_path.name,
        config_hash=cfg_hash,
        seed=int(seed),
        solver_mode="real",
        observation_mode="exact_sim",
        privileged_reward=False,
        repo_root=root,
    )
    git_hash = str(manifest_stub["git_hash"])

    rows: list[SolverMetrics] = []
    for cls, idx, inst, qp in suite:
        # Evaluation-only offline oracle objective (never exposed to solvers)
        _, oracle_obj = brute_force(qp)
        greedy_obj = float(greedy(inst).objective)
        for b_lvl in budget_levels:
            for nl in noise_levels:
                p2q = 0.005 if nl == 1 else 0.0
                p1q = p2q * 0.05 if nl == 1 else 0.0
                p_ro = 0.01 if nl == 1 else 0.0
                dev = OptimizerDeviceSpec(
                    topology=topology,  # type: ignore[arg-type]
                    p1q=p1q,
                    p2q=p2q,
                    p_ro=p_ro,
                    noise_level=nl,
                    provenance="synthetic",
                )
                for m_name in methods:
                    rows.append(
                        _evaluate_method_on_instance(
                            m_name,
                            inst,
                            qp,
                            budget_level=int(b_lvl),
                            cfg=cfg,
                            device=dev,
                            oracle_obj=float(oracle_obj),
                            greedy_obj=greedy_obj,
                            seed=int(seed),
                            inst_class=cls,
                            inst_idx=idx,
                            split=split,
                            cfg_hash=cfg_hash,
                            git_hash=git_hash,
                        )
                    )

    flat_records: list[dict[str, Any]] = []
    for r in rows:
        d = asdict(r)
        extra = d.pop("extra", {})
        d.update(extra)
        flat_records.append(d)

    df = pd.DataFrame(flat_records)
    raw_dir = out_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_gz_path = raw_dir / "track_a_solvers.csv.gz"
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    with gzip.GzipFile(filename="", mode="wb", fileobj=csv_gz_path.open("wb"), mtime=0) as gz:
        gz.write(csv_bytes)

    # Deterministic aggregate summary excluding laptop_wall_s (F-2 principle)
    agg_rows: list[dict[str, Any]] = []
    for m_name in methods:
        sub = df[df["method"] == m_name]
        feas_sub = sub[sub["feasible_found"] == True]  # noqa: E712
        agg_rows.append(
            {
                "method": m_name,
                "n_runs": int(len(sub)),
                "feasible_rate": float(sub["feasible_found"].mean()) if len(sub) > 0 else 0.0,
                "mean_norm_gap_feasible": (
                    float(feas_sub["norm_gap"].mean()) if len(feas_sub) > 0 else None
                ),
                "mean_gap_vs_greedy_feasible": (
                    float(feas_sub["gap_vs_greedy"].mean()) if len(feas_sub) > 0 else None
                ),
                "mean_p_alloc_feas": (
                    float(sub["p_alloc_feas"].mean()) if sub["p_alloc_feas"].notna().any() else None
                ),
                "mean_p_qubo_consistent": (
                    float(sub["p_qubo_consistent"].mean())
                    if sub["p_qubo_consistent"].notna().any()
                    else None
                ),
                "mean_n_evals": float(sub["n_evals"].mean()) if len(sub) > 0 else 0.0,
                "mean_n_2q": float(sub["n_2q"].mean()) if len(sub) > 0 else 0.0,
                "mean_depth": float(sub["depth"].mean()) if len(sub) > 0 else 0.0,
            }
        )

    summary_payload = {
        "profile": profile,
        "split": split,
        "seed": int(seed),
        "topology": topology,
        "budget_levels": [int(x) for x in budget_levels],
        "noise_levels": [int(x) for x in noise_levels],
        "methods": agg_rows,
        "config_hash": cfg_hash,
    }
    summary_text = json.dumps(summary_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (out_path / "summary.json").write_text(summary_text, encoding="utf-8")

    manifest_stub["trace_set_hash"] = sha256_bytes(csv_bytes)
    manifest_stub["steps_or_episodes"] = int(len(rows))
    manifest_stub["validation_metrics"] = {"summary_sha256": sha256_bytes(summary_text.encode("utf-8"))}
    (out_path / "manifest.json").write_text(
        json.dumps(manifest_stub, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return rows, out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5 Track-A static solver benchmark.")
    parser.add_argument("--profile", default="smoke", choices=("smoke", "standard", "full"))
    parser.add_argument("--split", default="val", choices=("train", "val", "test", "ood_topology"))
    parser.add_argument("--instances-per-class", type=int, default=None)
    parser.add_argument("--budget-levels", default="1")
    parser.add_argument("--noise-levels", default="0")
    parser.add_argument("--topology", default="ring")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    budgets = [int(x.strip()) for x in args.budget_levels.split(",") if x.strip()]
    noises = [int(x.strip()) for x in args.noise_levels.split(",") if x.strip()]
    rows, out_path = run_track_a_benchmark(
        profile=args.profile,
        split=args.split,
        budget_levels=budgets,
        noise_levels=noises,  # type: ignore[arg-type]
        topology=args.topology,
        instances_per_class=args.instances_per_class,
        seed=args.seed,
        final_unlocked=bool(args.final),
        out_dir=args.out if args.out else None,
    )
    print(f"Track-A complete ({len(rows)} rows) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
