"""Allocation decoder delegating strictly to Phase 3 QuboProblem.decode and check_allocation (§14.8)."""

from __future__ import annotations

import numpy as np

from qrapid.core.errors import ContractError
from qrapid.core.types import Allocation
from qrapid.quantum.qubo import QuboProblem


def decode_bits(bits: np.ndarray | list[int], qp: QuboProblem) -> Allocation:
    """Decode an (qp.n,) binary bitstring into a validated Allocation (§14.8).

    Feasibility is determined strictly via check_allocation(qp.instance, assign),
    never inferred from QUBO energy.
    """
    if not isinstance(qp, QuboProblem):
        raise ContractError(f"Expected QuboProblem, got {type(qp)!r}")
    return qp.decode(bits)
