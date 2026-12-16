"""Quantum QUBO/Ising representations (Phase 3); simulation engines & solvers added in Phase 5."""

from qrapid.quantum.ising import IsingProblem, ising_energies, pauli_terms, qubo_to_ising
from qrapid.quantum.qubo import (
    QuboBuilder,
    QuboProblem,
    VarRef,
    add_squared_linear,
    bits_matrix,
    brute_force_oracle,
    tune_penalties,
)

__all__ = [
    "IsingProblem",
    "QuboBuilder",
    "QuboProblem",
    "VarRef",
    "add_squared_linear",
    "bits_matrix",
    "brute_force_oracle",
    "ising_energies",
    "pauli_terms",
    "qubo_to_ising",
    "tune_penalties",
]
