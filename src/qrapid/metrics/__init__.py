"""Statistics, Pareto/hypervolume, and metric collectors (§14.12)."""

from qrapid.metrics.collectors import (
    EpisodeMetrics,
    SolverMetrics,
    compute_joint_reward_tick,
    episode_metrics_to_row,
    load_reward_scales,
    summarize_episode,
)
from qrapid.metrics.pareto import hypervolume, pareto_front
from qrapid.metrics.stats import (
    bootstrap_ci,
    brier,
    cliffs_delta_paired,
    cohens_dz,
    hodges_lehmann_shift,
    holm_bonferroni,
    jain_fairness,
    paired_wilcoxon,
    reliability_curve,
)

__all__ = [
    "EpisodeMetrics",
    "SolverMetrics",
    "bootstrap_ci",
    "brier",
    "cliffs_delta_paired",
    "cohens_dz",
    "compute_joint_reward_tick",
    "episode_metrics_to_row",
    "hodges_lehmann_shift",
    "holm_bonferroni",
    "hypervolume",
    "jain_fairness",
    "load_reward_scales",
    "paired_wilcoxon",
    "pareto_front",
    "reliability_curve",
    "summarize_episode",
]
