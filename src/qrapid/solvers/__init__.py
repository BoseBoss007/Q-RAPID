"""Classical solvers and round-level fallback orchestration (§10.2–§10.3)."""

from qrapid.solvers.cpsat import SolveResult, SolveStatus, solve_cpsat
from qrapid.solvers.fallback import FallbackReason, solve_round
from qrapid.solvers.heuristics import brute_force, greedy, local_search, random_sampling

__all__ = [
    "FallbackReason",
    "SolveResult",
    "SolveStatus",
    "brute_force",
    "greedy",
    "local_search",
    "random_sampling",
    "solve_cpsat",
    "solve_round",
]
