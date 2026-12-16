"""Track-B classical orchestration & baseline benchmark runner (Phase 4 / M1, §16.3, ADR-0003)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qrapid.baselines.schedulers import run_classical_s1_episode, run_scheduler_baseline  # noqa: E402
from qrapid.core.config import Config, load_config  # noqa: E402
from qrapid.core.seeding import derive_seed, make_rng  # noqa: E402
from qrapid.core.types import BackendSpec  # noqa: E402
from qrapid.envs.backends import load_catalog  # noqa: E402
from qrapid.envs.traces import generate_trace  # noqa: E402
from qrapid.eval.splits import (  # noqa: E402
    SplitName,
    draw_trace_seeds,
    generate_split_configs,
    verify_split_disjointness,
)
from qrapid.metrics.collectors import EpisodeMetrics  # noqa: E402

CLASSICAL_TRACK_B_SYSTEMS: tuple[str, ...] = (
    "S1",
    "fcfs",
    "round_robin",
    "best_fit",
    "min_min",
    "greedy_window",
    "cpsat_window",
    "cpsat_full_queue",
)


def run_classical_track_b(
    *,
    profile: str = "smoke",
    base_seed: int = 0,
    final_unlocked: bool = False,
    splits: tuple[SplitName, ...] = ("val",),
    systems: Sequence[str] = CLASSICAL_TRACK_B_SYSTEMS,
    cfg: Config | None = None,
    catalog: list[BackendSpec] | None = None,
    repo_root: Path | None = None,
    calibration_path: Path | str | None = None,
) -> tuple[list[EpisodeMetrics], list[str]]:
    """Run paired classical Track-B episodes over unlocked splits and return (metrics, trace_hashes)."""
    root = repo_root or _REPO_ROOT
    resolved_cfg = cfg or load_config(root / "configs" / "default.yaml")
    resolved_cat = catalog or load_catalog(root / "configs" / "backends" / "catalog_default.yaml")
    prof_raw = yaml.safe_load((root / "configs" / "profiles" / f"{profile}.yaml").read_text(encoding="utf-8"))
    eval_seeds_n = int(prof_raw.get("eval_seeds_per_config", 1))

    split_records = generate_split_configs(
        profile=profile,
        base_seed=base_seed,
        final_unlocked=final_unlocked,
        splits=splits,
        repo_root=root,
    )
    trace_seeds = draw_trace_seeds(split_records, eval_seeds_per_config=eval_seeds_n, base_seed=base_seed)
    verify_split_disjointness(split_records, trace_seeds)

    all_metrics: list[EpisodeMetrics] = []
    trace_hashes: list[str] = []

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
                trace = generate_trace(rec.family, scen_dict, resolved_cat, seed=tr_seed, split=sp)
                trace_hashes.append(trace.content_hash)

                for sys_id in systems:
                    ep_rng = make_rng(derive_seed(base_seed, "track_b", sys_id, sp, rec.config_id, tr_seed))
                    if sys_id == "S1":
                        em = run_classical_s1_episode(
                            trace,
                            resolved_cfg,
                            ep_rng,
                            catalog=resolved_cat,
                            calibration_path=calibration_path,
                        )
                    else:
                        em = run_scheduler_baseline(
                            sys_id,
                            trace,
                            resolved_cfg,
                            ep_rng,
                            catalog=resolved_cat,
                            calibration_path=calibration_path,
                        )
                    em.system = sys_id
                    em.split = sp
                    em.config_id = rec.config_id
                    em.seed = tr_seed
                    all_metrics.append(em)

    return all_metrics, trace_hashes


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track-B classical systems (Phase 4 / M1)")
    parser.add_argument("--profile", default="smoke", choices=("smoke", "standard", "full"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    splits: tuple[SplitName, ...] = ("val", "test") if args.final else ("val",)
    metrics, _ = run_classical_track_b(profile=args.profile, base_seed=args.seed, final_unlocked=args.final, splits=splits)
    print(f"Completed {len(metrics)} Track-B classical episodes (profile={args.profile})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
