"""Runtime configuration for CPU-only deterministic execution on Apple Silicon."""

from __future__ import annotations

import multiprocessing
import os
import resource
import sys

DEVICE: str = "cpu"


def configure_runtime(num_threads: int = 4) -> None:
    """Configure BLAS, PyTorch, and multiprocessing settings per §12.5."""
    os.environ.setdefault("OMP_NUM_THREADS", str(num_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(num_threads))
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(num_threads))

    import torch

    torch.set_num_threads(num_threads)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)

    current_method = multiprocessing.get_start_method(allow_none=True)
    if current_method != "spawn":
        multiprocessing.set_start_method("spawn", force=True)


def peak_rss_bytes() -> int:
    """Return current process peak RSS in bytes (normalised for macOS vs Linux)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(ru)
    return int(ru) * 1024


def peak_rss_mb() -> float:
    """Return current process peak RSS in MiB."""
    return peak_rss_bytes() / float(1024 * 1024)


def main() -> None:
    """Console entry point for `qrapid`."""
    configure_runtime()
    print("Q-RAPID runtime configured (DEVICE=cpu, deterministic=True).")
