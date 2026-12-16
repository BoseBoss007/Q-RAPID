"""Layer-B allocation model, eligibility filtering, costs, and feasibility (§5.1–§5.3, §14.3–§14.4)."""

from qrapid.allocation.costs import compute_defer_cost, option_raw_cost, raw_cost_matrix, resolve_e_ref
from qrapid.allocation.eligibility import eligible_options, eligible_options_with_stats
from qrapid.allocation.feasibility import (
    capacity_pairwise_is_exact,
    check_allocation,
    feasible_mask_bits,
    plan_capacity_encoding,
    qubit_count,
    slack_bit_count,
)
from qrapid.allocation.model import build_instance

__all__ = [
    "build_instance",
    "capacity_pairwise_is_exact",
    "check_allocation",
    "compute_defer_cost",
    "eligible_options",
    "eligible_options_with_stats",
    "feasible_mask_bits",
    "option_raw_cost",
    "plan_capacity_encoding",
    "qubit_count",
    "raw_cost_matrix",
    "resolve_e_ref",
    "slack_bit_count",
]
