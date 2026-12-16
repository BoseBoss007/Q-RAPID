"""M1 classical result aggregation, table export, and plot generation (§16.10, §17.5, ADR-0003)."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qrapid.core.config import Config, config_hash, save_config_snapshot  # noqa: E402
from qrapid.core.manifest import create_manifest, get_library_versions, sha256_json, write_manifest  # noqa: E402
from qrapid.metrics.collectors import EpisodeMetrics  # noqa: E402
from qrapid.metrics.plots import plot_classical_m1_suite  # noqa: E402
from qrapid.metrics.tables import (  # noqa: E402
    summarize_metrics_json,
    write_classical_tables,
    write_episode_csv_gz,
    write_runtime_overhead_json,
)


def aggregate_classical_m1(
    metrics_list: Sequence[EpisodeMetrics],
    out_dir: str | Path,
    cfg: Config,
    *,
    trace_hashes: Sequence[str] = (),
    seed: int = 0,
    repo_root: Path | None = None,
    write_csv: bool = True,
) -> dict[str, Any]:
    """Write M1 classical benchmark artefacts (separating deterministic summaries from wall-clock telemetry)."""
    root = repo_root or _REPO_ROOT
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg_h = save_config_snapshot(cfg, out / "config_snapshot.yaml")
    env_info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "library_versions": get_library_versions(),
    }
    (out / "env_info.json").write_text(json.dumps(env_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    csv_path = out / "raw" / "track_b_episodes.csv.gz"
    if write_csv:
        csv_path = write_episode_csv_gz(metrics_list, csv_path)
    summary = summarize_metrics_json(metrics_list, out / "summary" / "summary.json", seed=seed)
    overhead = write_runtime_overhead_json(metrics_list, out / "summary" / "runtime_overhead.json", seed=seed)
    table_paths = write_classical_tables(summary, out / "tables")
    plot_paths = plot_classical_m1_suite(metrics_list, out / "plots")

    trace_set_h = sha256_json(sorted(trace_hashes)) if trace_hashes else ""
    manifest = create_manifest(
        agent="classical_m1",
        system="classical_m1_suite",
        run_id=out.name,
        config_hash=cfg_h or config_hash(cfg),
        seed=seed,
        solver_mode="real",
        observation_mode="shot_estimated",
        privileged_reward=False,
        trace_set_hash=trace_set_h,
        steps_or_episodes=len(metrics_list),
        validation_metrics={"n_episodes": len(metrics_list), "n_groups": len(summary.get("groups", {}))},
        selected=False,
        repo_root=root,
    )
    manifest_path = write_manifest(manifest, out / "manifest.json")

    return {
        "out_dir": out,
        "csv_path": csv_path,
        "summary_path": out / "summary" / "summary.json",
        "overhead_path": out / "summary" / "runtime_overhead.json",
        "table_paths": table_paths,
        "plot_paths": plot_paths,
        "manifest_path": manifest_path,
        "summary": summary,
        "overhead": overhead,
    }
