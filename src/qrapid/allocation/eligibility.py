"""Option eligibility filtering, chance constraints, and cost pruning (§5.2, §7.4, §14.3)."""

from __future__ import annotations

from pathlib import Path

from qrapid.allocation.costs import option_raw_cost, resolve_e_ref
from qrapid.core.config import ObjectiveWeights
from qrapid.core.constants import MAX_ELIGIBLE_PER_JOB
from qrapid.core.types import BackendState, ChanceConfig, FeedbackMask, Job, OptionEstimate
from qrapid.envs.backends import estimate_option_from_state


def eligible_options_with_stats(
    job: Job,
    backends: list[BackendState],
    now: int,
    opt_latency_s: float,
    weights: ObjectiveWeights,
    chance: ChanceConfig,
    *,
    e_ref: float | None = None,
    calibration_path: Path | str | None = None,
    feedback_mask: FeedbackMask | None = None,
    energy_price: float = 0.10,
    max_eligible: int = MAX_ELIGIBLE_PER_JOB,
) -> tuple[list[OptionEstimate], int]:
    """Return pruned sorted options and count of pruned excess options."""
    e_ref_val = resolve_e_ref({"E_ref": e_ref, "calibration_path": calibration_path})
    candidates: list[tuple[float, int, OptionEstimate]] = []
    for b_idx, state in enumerate(backends):
        est = estimate_option_from_state(
            state,
            job,
            now,
            opt_latency_s=opt_latency_s,
            backend_idx=b_idx,
            chance=chance,
            feedback_mask=feedback_mask,
            energy_price=energy_price,
        )
        if est is None:
            continue
        cost = option_raw_cost(job, est, weights, now, e_ref=e_ref_val, slots=state.spec.slots)
        candidates.append((cost, b_idx, est))

    candidates.sort(key=lambda item: (item[0], item[1]))
    limit = max(0, int(max_eligible))
    kept = [item[2] for item in candidates[:limit]]
    pruned_count = max(0, len(candidates) - len(kept))
    return kept, pruned_count


def eligible_options(
    job: Job,
    backends: list[BackendState],
    now: int,
    opt_latency_s: float,
    weights: ObjectiveWeights,
    chance: ChanceConfig,
    *,
    e_ref: float | None = None,
    calibration_path: Path | str | None = None,
    feedback_mask: FeedbackMask | None = None,
    energy_price: float = 0.10,
    max_eligible: int = MAX_ELIGIBLE_PER_JOB,
) -> list[OptionEstimate]:
    """Evaluate §7.4 hard checks and §5.2 chance constraints; return sorted options pruned to <= MAX_ELIGIBLE_PER_JOB."""
    kept, _ = eligible_options_with_stats(
        job,
        backends,
        now,
        opt_latency_s,
        weights,
        chance,
        e_ref=e_ref,
        calibration_path=calibration_path,
        feedback_mask=feedback_mask,
        energy_price=energy_price,
        max_eligible=max_eligible,
    )
    return kept
