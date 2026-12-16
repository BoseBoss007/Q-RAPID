"""Master benchmark entrypoint supporting Phase 4 classical M1 smoke & selective stages (§16.10, F-3)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from experiments.aggregate_and_plot import aggregate_classical_m1  # noqa: E402
from experiments.track_b_orchestration import CLASSICAL_TRACK_B_SYSTEMS, run_classical_track_b  # noqa: E402
from qrapid.core.config import Config, load_config, save_config_snapshot  # noqa: E402
from qrapid.core.errors import ContractError  # noqa: E402
from qrapid.core.manifest import get_library_versions  # noqa: E402
from qrapid.envs.backends import load_catalog  # noqa: E402
from qrapid.envs.traces import generate_trace  # noqa: E402
from qrapid.eval.splits import (  # noqa: E402
    SplitName,
    draw_trace_seeds,
    generate_split_configs,
    verify_split_disjointness,
)
from qrapid.metrics.collectors import EpisodeMetrics  # noqa: E402
from qrapid.metrics.tables import write_episode_csv_gz  # noqa: E402

CLASSICAL_STAGES: tuple[str, ...] = ("env", "traces", "trackB", "aggregate")
FUTURE_STAGES: tuple[str, ...] = ("trackA", "train", "sensitivity", "studies", "ext")


def _quantum_modules_available(repo_root: Path) -> bool:
    vqe_file = repo_root / "src" / "qrapid" / "quantum" / "vqe.py"
    orch_file = repo_root / "src" / "qrapid" / "raqo" / "orchestrator.py"
    return vqe_file.exists() and vqe_file.stat().st_size > 0 and orch_file.exists() and orch_file.stat().st_size > 0


def _stage_env(root: Path, out: Path, cfg: Config) -> None:
    env_rep = root / "docs" / "ENV_REPORT.md"
    if not env_rep.exists():
        raise FileNotFoundError(f"Missing Phase 0 verification report: {env_rep}")
    out.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, out / "config_snapshot.yaml")
    env_info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "library_versions": get_library_versions(),
    }
    (out / "env_info.json").write_text(json.dumps(env_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _stage_traces(
    root: Path,
    out: Path,
    *,
    profile: str,
    seed: int,
    final_unlocked: bool,
    splits: tuple[SplitName, ...],
) -> list[str]:
    cat = load_catalog(root / "configs" / "backends" / "catalog_default.yaml")
    prof_raw = yaml.safe_load((root / "configs" / "profiles" / f"{profile}.yaml").read_text(encoding="utf-8"))
    eval_seeds_n = int(prof_raw.get("eval_seeds_per_config", 1))
    split_records = generate_split_configs(
        profile=profile,
        base_seed=seed,
        final_unlocked=final_unlocked,
        splits=splits,
        repo_root=root,
    )
    trace_seeds = draw_trace_seeds(split_records, eval_seeds_per_config=eval_seeds_n, base_seed=seed)
    verify_split_disjointness(split_records, trace_seeds)

    trace_hashes: list[str] = []
    trace_entries: list[dict[str, object]] = []
    for sp in splits:
        recs = split_records[sp]
        seeds_flat = trace_seeds[sp]
        cursor = 0
        for rec in recs:
            scen_dict = {
                "family": rec.config.family,
                "params": dict(rec.config.params),
                "job_mix": dict(rec.config.job_mix),
                "horizon_ticks": rec.config.horizon_ticks,
                "config_id": rec.config_id,
            }
            for _ in range(eval_seeds_n):
                tr_seed = seeds_flat[cursor]
                cursor += 1
                tr = generate_trace(rec.family, scen_dict, cat, seed=tr_seed, split=sp)
                trace_hashes.append(tr.content_hash)
                trace_entries.append(
                    {"split": sp, "config_id": rec.config_id, "seed": tr_seed, "content_hash": tr.content_hash}
                )
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces_manifest.json").write_text(
        json.dumps({"profile": profile, "seed": seed, "traces": trace_entries}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return trace_hashes


def _load_episodes_from_csv(csv_path: Path) -> list[EpisodeMetrics]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot run aggregate stage without raw CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    loaded: list[EpisodeMetrics] = []
    for row in df.to_dict(orient="records"):
        row["fallback_by_reason"] = json.loads(str(row.get("fallback_by_reason", "{}")))
        row["laptop_wall_breakdown"] = json.loads(str(row.get("laptop_wall_breakdown", "{}")))
        for opt_col in (
            "q_feasible_rate",
            "p_alloc_feas_mean",
            "p_qubo_consistent_mean",
            "norm_gap_vs_oracle_mean",
            "gap_vs_greedy_mean",
            "train_seed",
            "system",
            "split",
            "config_id",
            "git_hash",
            "config_hash",
        ):
            if pd.isna(row.get(opt_col)):
                row[opt_col] = None
        if row.get("seed") is not None and not pd.isna(row.get("seed")):
            row["seed"] = int(row["seed"])
        else:
            row["seed"] = None
        loaded.append(EpisodeMetrics(**row))
    return loaded


def run_classical_smoke(
    *,
    profile: str = "smoke",
    seed: int = 0,
    final_unlocked: bool = False,
    out_dir: str | Path | None = None,
    repo_root: Path | None = None,
    stages: Sequence[str] | None = None,
) -> Path:
    """Execute Phase 4 M1 classical pipeline over selected stages (default: env,traces,trackB,aggregate)."""
    root = repo_root or _REPO_ROOT
    cfg = load_config(root / "configs" / "default.yaml")
    splits: tuple[SplitName, ...] = ("val", "test") if final_unlocked else ("val",)
    out = Path(out_dir) if out_dir is not None else (root / "results" / f"m1_{profile}_seed{seed}")
    active_stages = tuple(stages) if stages else CLASSICAL_STAGES

    trace_hashes: list[str] = []
    metrics: list[EpisodeMetrics] | None = None

    if "env" in active_stages:
        _stage_env(root, out, cfg)
    if "traces" in active_stages:
        trace_hashes = _stage_traces(
            root, out, profile=profile, seed=seed, final_unlocked=final_unlocked, splits=splits
        )
    if "trackB" in active_stages:
        metrics, tb_hashes = run_classical_track_b(
            profile=profile,
            base_seed=seed,
            final_unlocked=final_unlocked,
            splits=splits,
            systems=CLASSICAL_TRACK_B_SYSTEMS,
            cfg=cfg,
            repo_root=root,
        )
        if not trace_hashes:
            trace_hashes = tb_hashes
        write_episode_csv_gz(metrics, out / "raw" / "track_b_episodes.csv.gz")
    if "aggregate" in active_stages:
        if metrics is None:
            metrics = _load_episodes_from_csv(out / "raw" / "track_b_episodes.csv.gz")
        aggregate_classical_m1(
            metrics,
            out,
            cfg,
            trace_hashes=trace_hashes,
            seed=seed,
            repo_root=root,
            write_csv=("trackB" not in active_stages),
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Q-RAPID benchmark runner (§16.10; M1 classical mode in Phase 4)")
    parser.add_argument("--profile", default="smoke", choices=("smoke", "standard", "full"))
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--classical-only", action="store_true")
    parser.add_argument("--stages", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extensions", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    if args.extensions:
        raise NotImplementedError("Extensions E1-E3 cannot run before Milestone M2 (Phase 11).")

    quantum_ready = _quantum_modules_available(_REPO_ROOT)
    requested_list = [s.strip() for s in args.stages.split(",") if s.strip()]
    known_stages = set(CLASSICAL_STAGES) | set(FUTURE_STAGES)
    unknown = [s for s in requested_list if s not in known_stages]
    if unknown:
        raise ContractError(f"Unknown stage name(s): {unknown}; expected subset of {sorted(known_stages)}")
    unimpl = [s for s in requested_list if s not in CLASSICAL_STAGES]
    if unimpl and not quantum_ready:
        raise NotImplementedError(f"Requested stages {unimpl} require Phases 5-10.")

    if args.estimate:
        print(f"Estimated runtime for classical M1 {args.profile}: < 1 minute (budget={args.max_hours}h)")
        return 0

    if not args.classical_only and not quantum_ready and args.profile != "smoke":
        raise NotImplementedError(
            "Full quantum/RL benchmark stages require Phases 5-10; pass --classical-only for M1 runs."
        )

    out_path = Path(args.out) if args.out else (_REPO_ROOT / "results" / f"m1_{args.profile}_seed{args.seed}")
    result_dir = run_classical_smoke(
        profile=args.profile,
        seed=args.seed,
        final_unlocked=args.final,
        out_dir=out_path,
        repo_root=_REPO_ROOT,
        stages=requested_list if requested_list else None,
    )
    print(f"M1 classical smoke complete -> {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
