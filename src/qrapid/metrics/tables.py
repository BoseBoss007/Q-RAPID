"""M1 classical summary tables and CSV/JSON exporters (§16.10, §17.3, ADR-0003).

Reproducibility boundary (F-2):
- Bit-for-bit reproducible across identical runs: `summary/summary.json`,
  `tables/classical_m1_summary.{csv,tex}`, `config_snapshot.yaml`, and all
  non-wall-time columns of `raw/track_b_episodes.csv.gz`.
- Machine-dependent runtime telemetry (excluded from deterministic summaries):
  `summary/runtime_overhead.json` and `laptop_wall_*` / `modelled_latency_mean_s`
  columns in `raw/track_b_episodes.csv.gz`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from qrapid.core.errors import ContractError
from qrapid.metrics.collectors import EpisodeMetrics, episode_metrics_to_row
from qrapid.metrics.stats import bootstrap_ci

DETERMINISTIC_SUMMARY_METRICS: tuple[str, ...] = (
    "joint_reward",
    "sla_real_rate",
    "profit",
    "client_cost_net_mean",
    "latency_norm_mean",
    "utilisation",
    "deferral_rate",
    "expiry_rate",
    "fallback_rate",
)

RUNTIME_TELEMETRY_METRICS: tuple[str, ...] = (
    "laptop_wall_total_s",
    "modelled_latency_mean_s",
)


def verify_rows_hygiene(rows: Sequence[dict[str, Any]]) -> None:
    """Refuse surrogate-mode, privileged-reward, or exact-sim observation rows (§17.5)."""
    for idx, row in enumerate(rows):
        if row.get("solver_mode") == "surrogate":
            raise ContractError(f"Row {idx} has solver_mode='surrogate', prohibited in reported tables (§17.5)")
        if int(row.get("privileged_reward", 0)) == 1:
            raise ContractError(f"Row {idx} has privileged_reward=1, prohibited in main reported tables (§17.5)")
        if row.get("observation_mode") == "exact_sim":
            raise ContractError(f"Row {idx} has observation_mode='exact_sim', prohibited for agent rows (§17.5)")


def _rows_from_input(metrics_or_rows: Sequence[EpisodeMetrics | dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in metrics_or_rows:
        if isinstance(item, EpisodeMetrics):
            rows.append(episode_metrics_to_row(item))
        elif isinstance(item, dict):
            rows.append(dict(item))
        else:
            raise ContractError(f"Expected EpisodeMetrics or dict row, got {type(item)!r}")
    verify_rows_hygiene(rows)
    return rows


def _aggregate_group_stats(
    rows: Sequence[dict[str, Any]],
    metric_cols: Sequence[str],
    *,
    seed: int,
) -> dict[str, Any]:
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    groups: dict[str, Any] = {}
    for (sys_name, split_name), sub in df.groupby(["system", "split"], dropna=False, sort=True):
        g_key = f"{sys_name}|{split_name}"
        stats_dict: dict[str, Any] = {}
        for col in metric_cols:
            if col not in sub.columns:
                continue
            vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if vals.size == 0:
                continue
            mean_v, ci_lo, ci_hi = bootstrap_ci(vals, stat=np.mean, n_boot=2000, seed=seed)
            q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
            sd_v = float(np.std(vals, ddof=1)) if vals.size >= 2 else 0.0
            stats_dict[col] = {
                "n": int(vals.size),
                "mean": float(mean_v),
                "sd": sd_v,
                "ci95_low": float(ci_lo),
                "ci95_high": float(ci_hi),
                "median": float(q50),
                "iqr": float(q75 - q25),
            }
        groups[g_key] = stats_dict
    return groups


def write_episode_csv_gz(metrics_list: Sequence[EpisodeMetrics], out_path: str | Path) -> Path:
    """Export EpisodeMetrics list to gzipped CSV after reporting-hygiene check."""
    rows = _rows_from_input(metrics_list)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, compression="gzip")
    return path


def summarize_metrics_json(
    metrics_or_rows: Sequence[EpisodeMetrics | dict[str, Any]],
    out_path: str | Path,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Write deterministic per-(system, split) summary JSON (excludes machine-dependent wall timings) (F-2)."""
    rows = _rows_from_input(metrics_or_rows)
    summary: dict[str, Any] = {
        "groups": _aggregate_group_stats(rows, DETERMINISTIC_SUMMARY_METRICS, seed=seed)
    }
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def write_runtime_overhead_json(
    metrics_or_rows: Sequence[EpisodeMetrics | dict[str, Any]],
    out_path: str | Path,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Write machine-dependent wall-clock and latency telemetry separately from deterministic summaries (F-2)."""
    rows = _rows_from_input(metrics_or_rows)
    overhead: dict[str, Any] = {
        "note": "Machine-dependent wall-clock telemetry; excluded from deterministic summary.json hash.",
        "groups": _aggregate_group_stats(rows, RUNTIME_TELEMETRY_METRICS, seed=seed),
    }
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overhead, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return overhead


def write_classical_tables(summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Write deterministic M1 classical summary CSV and LaTeX tables."""
    table_dir = Path(out_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for g_key, cols in sorted(summary.get("groups", {}).items()):
        sys_name, split_name = g_key.split("|", 1)
        row: dict[str, Any] = {"system": sys_name, "split": split_name}
        for metric_name, st in sorted(cols.items()):
            row[f"{metric_name}_mean"] = st["mean"]
            row[f"{metric_name}_sd"] = st["sd"]
            row[f"{metric_name}_ci95"] = f"[{st['ci95_low']:.4f}, {st['ci95_high']:.4f}]"
        records.append(row)

    df = pd.DataFrame(records)
    csv_path = table_dir / "classical_m1_summary.csv"
    tex_path = table_dir / "classical_m1_summary.tex"
    df.to_csv(csv_path, index=False)
    tex_path.write_text(df.to_latex(index=False, float_format="%.4f") if not df.empty else "% empty\n", encoding="utf-8")
    return [csv_path, tex_path]
