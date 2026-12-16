"""Domain-specific exception hierarchy for Q-RAPID."""

from __future__ import annotations


class QubitBudgetExceeded(Exception):
    """Raised when qubit count or estimated memory exceeds the configured cap."""

    def __init__(self, n: int, cap: int | float, message: str | None = None) -> None:
        self.n = n
        self.cap = cap
        super().__init__(message or f"Qubit/memory budget exceeded: n={n}, cap={cap}")


class InfeasibleInstance(Exception):
    """Raised when an allocation instance has no feasible assignment."""


class ContractError(Exception):
    """Raised on shape, dtype, or observability contract violations."""
