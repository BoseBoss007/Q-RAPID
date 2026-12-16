"""Core constants and statevector/peak-memory guards for Q-RAPID."""

from __future__ import annotations

from typing import Literal

from qrapid.core.errors import QubitBudgetExceeded

PY_VERSION_REQUIRED: tuple[int, int] = (3, 12)

QUBIT_CAP_HARD: int = 14
QUBIT_CAP_TRAIN: int = 12
QUBIT_CAP_SMOKE: int = 9

MAX_OPTIONS_PER_JOB: int = 4
MAX_ELIGIBLE_PER_JOB: int = 3
K_MAX_GATES: int = 24
A_MAX: int = 256

STATE_DIM_DDQN: int = 48
OBS_DIM_PPO: int = 64

M_MAX: int = 4
M_MAX_GRAPH: int = 8
JOBS_Q_MAX: int = 16

SHOTS_FINAL: int = 1024
SHOTS_STATE: int = 256

MEM_CEILING_MB: int = 512
N_WORKERS: int = 4

HORIZON_TICKS: int = 120
TICK_SECONDS: int = 60

# Calibrated planning multipliers (baseline estimates from §5.9; measured in Phase 0)
W_SIM_NUMPY: int = 3
W_SIM_PENNYLANE: int = 4

MemoryMode = Literal["numpy", "pennylane_backprop", "pennylane_adjoint"]


def statevector_bytes(n: int) -> int:
    """Return raw complex128 statevector memory M(n) = 16 * 2**n in bytes."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return 16 * (1 << n)


def memory_estimate_bytes(n: int, n_gates: int, mode: MemoryMode) -> int:
    """Estimate peak simulation memory in bytes per §5.9 and §12.6.

    peak(n, g, mode) = w_sim * M(n) + [mode == "pennylane_backprop"] * g * M(n)
                       + 3 * 8 * 2**n + n * 2**n
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n_gates < 0:
        raise ValueError(f"n_gates must be non-negative, got {n_gates}")

    if mode == "numpy":
        w_sim = W_SIM_NUMPY
        backprop_factor = 0
    elif mode == "pennylane_backprop":
        w_sim = W_SIM_PENNYLANE
        backprop_factor = n_gates
    elif mode == "pennylane_adjoint":
        w_sim = W_SIM_PENNYLANE
        backprop_factor = 0
    else:
        raise ValueError(f"Unknown memory estimation mode: {mode!r}")

    m_n = statevector_bytes(n)
    n_states = 1 << n
    aux_bytes = (3 * 8 * n_states) + (n * n_states)
    return (w_sim + backprop_factor) * m_n + aux_bytes


def memory_estimate_mb(n: int, n_gates: int, mode: MemoryMode) -> float:
    """Return estimated peak simulation memory in MiB."""
    return memory_estimate_bytes(n, n_gates, mode) / float(1024 * 1024)


def assert_memory_ok(
    n: int,
    n_gates: int,
    mode: MemoryMode,
    ceiling_mb: float = MEM_CEILING_MB,
) -> None:
    """Raise QubitBudgetExceeded if estimated peak memory exceeds ceiling_mb."""
    est_mb = memory_estimate_mb(n, n_gates, mode)
    if est_mb > ceiling_mb:
        raise QubitBudgetExceeded(
            n,
            ceiling_mb,
            message=(
                f"Estimated memory {est_mb:.2f} MiB for n={n}, n_gates={n_gates}, "
                f"mode={mode!r} exceeds ceiling {ceiling_mb:.2f} MiB"
            ),
        )
