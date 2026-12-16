"""Shared pytest fixtures for Q-RAPID."""

from __future__ import annotations

from pathlib import Path

import pytest

from qrapid.core.config import Config, load_config
from qrapid.core.runtime import configure_runtime
from qrapid.core.seeding import make_rng

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def _configure_runtime_session() -> None:
    configure_runtime()


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def default_config() -> Config:
    return load_config(REPO_ROOT / "configs" / "default.yaml")


@pytest.fixture
def rng():
    return make_rng(0)
