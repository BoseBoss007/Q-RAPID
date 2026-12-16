"""Deterministic random number seeding utilities."""

from __future__ import annotations

import hashlib

import numpy as np


def derive_seed(seed: int, *tags: str | int) -> int:
    """Derive a deterministic 64-bit integer seed from a base seed and tags."""
    payload = "|".join([str(seed), *(str(t) for t in tags)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def make_rng(seed: int | np.random.SeedSequence) -> np.random.Generator:
    """Create a numpy Generator from an integer seed or SeedSequence."""
    return np.random.default_rng(seed)


def spawn_rngs(seed: int | np.random.SeedSequence, n: int) -> list[np.random.Generator]:
    """Spawn n independent numpy Generator streams from a base seed."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    seq = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    children = seq.spawn(n)
    return [np.random.default_rng(child) for child in children]


def seed_torch(seed: int) -> None:
    """Seed PyTorch CPU RNG deterministically."""
    import torch

    torch.manual_seed(int(seed))
