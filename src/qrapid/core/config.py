"""Pydantic configuration models and YAML loader (§14.1, §14.14)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from qrapid.core.types import ChanceConfig, RewardConfig


class ObjectiveWeights(BaseModel):
    """Allocation planning objective weights (§5.3, §7.5)."""

    alpha: float
    beta: float
    gamma: float
    delta: float
    epsilon: float
    eta: float
    zeta: float


class PenaltyConfig(BaseModel):
    """QUBO penalty configuration (§9.1, §14.14)."""

    kappa_A: float = 2.0
    kappa_B: float = 2.0
    kappa_C: float = 2.0
    capacity_mode: Literal["auto", "pairwise", "slack"] = "auto"
    global_budget_mode: Literal["decoder"] = "decoder"
    tune: bool = False
    kappa_max: float = 16.0
    kappa_growth: float = 1.5
    max_ratio_to_cmax: float = 20.0


class BudgetLevel(BaseModel):
    """Solver budget specification (§14.8, §14.14)."""

    max_evals: int
    max_gates: int
    shots_final: int
    time_limit_s: float


class Config(BaseModel):
    """Top-level validated configuration (§14.14)."""

    seed: int = 0
    qubit_cap_hard: int = 14
    qubit_cap_train: int = 12
    penalties: PenaltyConfig
    budgets: dict[int, BudgetLevel]
    chance: ChanceConfig
    reward: RewardConfig
    opt_device_timing: dict[str, Any]
    cpsat_time_limit_s: float = 1.0
    refund_fraction: float = 0.5
    energy_price: float = 0.10
    extensions: dict[str, bool]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """Load YAML config from path, apply optional nested overrides, and validate."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if overrides:
        raw = _deep_merge(raw, overrides)
    return Config.model_validate(raw)


def config_hash(cfg: Config) -> str:
    """Return a deterministic SHA-256 hex digest of the resolved config."""
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_config_snapshot(cfg: Config, path: str | Path) -> str:
    """Write resolved config snapshot as YAML and return its config_hash."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return config_hash(cfg)
