"""Versioning, hashing, and run/model manifest helpers (§15.5, Appendix C)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    """Return SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    """Return deterministic SHA-256 hex digest of a JSON-serialisable object."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_bytes(canonical.encode("utf-8"))


def get_git_hash(repo_root: str | Path | None = None) -> str:
    """Return current git HEAD commit hash, or 'uncommitted' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "uncommitted"


def get_library_versions() -> dict[str, str]:
    """Collect installed versions of key scientific dependencies."""
    pkgs = [
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "pydantic",
        "pennylane",
        "pennylane-lightning",
        "torch",
        "gymnasium",
        "stable-baselines3",
        "ortools",
        "fastapi",
        "streamlit",
        "mlflow",
    ]
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def create_manifest(
    *,
    agent: str,
    system: str,
    run_id: str,
    config_hash: str,
    seed: int,
    train_seed: int | None = None,
    solver_mode: str = "real",
    observation_mode: str = "shot_estimated",
    privileged_reward: bool = False,
    trace_set_hash: str = "",
    steps_or_episodes: int = 0,
    validation_metrics: dict[str, Any] | None = None,
    selected: bool = False,
    freeze_hash: str | None = None,
    plan_version: str = "V2",
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Construct a run/model manifest conforming to Appendix C."""
    return {
        "agent": agent,
        "system": system,
        "run_id": run_id,
        "git_hash": get_git_hash(repo_root),
        "plan_version": plan_version,
        "config_hash": config_hash,
        "trace_set_hash": trace_set_hash,
        "seed": seed,
        "train_seed": train_seed,
        "solver_mode": solver_mode,
        "observation_mode": observation_mode,
        "privileged_reward": bool(privileged_reward),
        "library_versions": get_library_versions(),
        "steps_or_episodes": steps_or_episodes,
        "validation_metrics": validation_metrics or {},
        "selected": bool(selected),
        "freeze_hash": freeze_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def write_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    """Write a manifest JSON file deterministically and return its path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a manifest JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
