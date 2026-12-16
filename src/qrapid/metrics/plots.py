"""Minimal M1 classical summary plots (300 dpi PNG + PDF, headless Agg backend) (§16.10, M1)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qrapid.metrics.collectors import EpisodeMetrics, episode_metrics_to_row


def plot_classical_m1_suite(metrics_list: Sequence[EpisodeMetrics], plot_dir: str | Path) -> list[Path]:
    """Generate M1 classical Track-B comparison plots (P07/P08/P16 classical subset)."""
    out_dir = Path(plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not metrics_list:
        return []

    df = pd.DataFrame([episode_metrics_to_row(m) for m in metrics_list])
    df["system"] = df["system"].fillna("unknown").astype(str)
    grouped = df.groupby("system", sort=True)

    systems = list(grouped.groups.keys())
    x = np.arange(len(systems), dtype=np.float64)
    created: list[Path] = []

    # 1. Joint reward & SLA bar comparison
    means_jr = [float(grouped.get_group(s)["joint_reward"].mean()) for s in systems]
    means_sla = [float(grouped.get_group(s)["sla_real_rate"].mean()) for s in systems]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(x, means_jr, color="#2c6fbb")
    ax1.set_xticks(x)
    ax1.set_xticklabels(systems, rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("Mean Joint Reward")
    ax1.set_title("M1 Classical Joint Reward")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, means_sla, color="#2e8b57")
    ax2.set_xticks(x)
    ax2.set_xticklabels(systems, rotation=30, ha="right", fontsize=8)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("SLA Compliance Rate")
    ax2.set_title("M1 Realised SLA Rate")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    for ext in ("png", "pdf"):
        p = out_dir / f"P07_m1_classical_reward_sla.{ext}"
        fig.savefig(p, dpi=300)
        created.append(p)
    plt.close(fig)

    # 2. Client net cost vs provider profit scatter
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    for s in systems:
        sub = grouped.get_group(s)
        ax.scatter(
            float(sub["client_cost_net_mean"].mean()),
            float(sub["profit"].mean()),
            label=s,
            s=65,
        )
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean Client Net Cost / Budget")
    ax.set_ylabel("Mean Episode Profit (signed)")
    ax.set_title("M1 Client Cost vs Provider Profit (Classical Baselines)")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    for ext in ("png", "pdf"):
        p = out_dir / f"P08_m1_classical_tradeoff.{ext}"
        fig.savefig(p, dpi=300)
        created.append(p)
    plt.close(fig)

    return created
