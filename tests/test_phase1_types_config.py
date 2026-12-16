"""Phase 1 acceptance gate tests (Gate 1: core types, config, memory guard, seeding, manifest)."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from qrapid.agents.observable import BackendObs, ContextObs, ObservableState, WorkloadObs
from qrapid.core.config import Config, config_hash, load_config, save_config_snapshot
from qrapid.core.constants import (
    A_MAX,
    K_MAX_GATES,
    OBS_DIM_PPO,
    QUBIT_CAP_HARD,
    QUBIT_CAP_SMOKE,
    QUBIT_CAP_TRAIN,
    STATE_DIM_DDQN,
    assert_memory_ok,
    memory_estimate_bytes,
    statevector_bytes,
)
from qrapid.core.errors import QubitBudgetExceeded
from qrapid.core.manifest import create_manifest, load_manifest, sha256_json, write_manifest
from qrapid.core.seeding import derive_seed, spawn_rngs
from qrapid.core.types import SolverTelemetry

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.gate1
def test_config_roundtrip_and_validation(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg.qubit_cap_hard == QUBIT_CAP_HARD == 14
    assert cfg.qubit_cap_train == QUBIT_CAP_TRAIN == 12
    assert QUBIT_CAP_SMOKE == 9
    assert OBS_DIM_PPO == 64
    assert STATE_DIM_DDQN == 48
    assert A_MAX == 256
    assert K_MAX_GATES == 24
    assert cfg.penalties.tune is False
    assert all(v is False for v in cfg.extensions.values())

    snap_path = tmp_path / "config_snapshot.yaml"
    h1 = save_config_snapshot(cfg, snap_path)
    cfg2 = load_config(snap_path)
    h2 = config_hash(cfg2)
    assert h1 == h2
    assert cfg == cfg2

    # Validation errors on malformed config
    bad_path = tmp_path / "bad.yaml"
    bad_raw = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    bad_raw["penalties"]["capacity_mode"] = "invalid_mode"
    bad_path.write_text(yaml.safe_dump(bad_raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad_path)

    # Extensions configs disabled by default
    for ext_file in ("e1_warmstart.yaml", "e2_graph.yaml", "e3_bargaining.yaml"):
        ext_cfg = yaml.safe_load((REPO_ROOT / "configs" / "extensions" / ext_file).read_text(encoding="utf-8"))
        assert ext_cfg["enabled"] is False


@pytest.mark.gate1
def test_statevector_and_memory_guard() -> None:
    assert statevector_bytes(14) == 262144
    assert statevector_bytes(20) == 16 * (2**20)
    assert statevector_bytes(30) == 16 * (2**30)

    for mode in ("numpy", "pennylane_backprop", "pennylane_adjoint"):
        prev = 0
        for n in (1, 4, 8, 12, 14, 20):
            cur = memory_estimate_bytes(n, 24, mode)
            assert cur > prev, f"memory_estimate_bytes not strictly monotone for mode={mode}, n={n}"
            prev = cur

    # n=14 fits comfortably under 512 MiB ceiling
    assert_memory_ok(14, 24, "numpy")
    assert_memory_ok(14, 24, "pennylane_backprop")

    # n=30 MUST raise QubitBudgetExceeded
    with pytest.raises(QubitBudgetExceeded):
        assert_memory_ok(30, 24, "numpy")


@pytest.mark.gate1
def test_observable_state_whitelist_no_hidden_or_oracle_fields() -> None:
    expected_top = {"backends", "workload", "context", "telemetry"}
    expected_backend = {
        "free_slots_frac",
        "f_ref_est",
        "f_sigma",
        "available",
        "queue_est",
        "queue_sigma",
        "price_est",
        "exec_ref",
        "energy_ref",
        "provisioned",
    }
    expected_workload = {
        "queue_len",
        "mean_n_qubits",
        "mean_slack",
        "mean_budget",
        "mean_f_min",
        "mean_priority",
        "arrival_rate_ema",
        "urgent_fraction",
    }
    expected_context = {
        "t_frac",
        "price_trend",
        "backlog_age",
        "sla_viol_ema",
        "util_ema",
        "deferral_ema",
    }
    expected_telemetry = {
        "fallback_rate_ema",
        "p_alloc_feas_ema",
        "opt_latency_ema_ticks",
        "gap_vs_greedy_ema",
        "last_route",
        "last_budget",
    }

    assert {f.name for f in dataclasses.fields(ObservableState)} == expected_top
    assert {f.name for f in dataclasses.fields(BackendObs)} == expected_backend
    assert {f.name for f in dataclasses.fields(WorkloadObs)} == expected_workload
    assert {f.name for f in dataclasses.fields(ContextObs)} == expected_context
    assert {f.name for f in dataclasses.fields(SolverTelemetry)} == expected_telemetry

    forbidden_tokens = ("true", "oracle", "backlog_ticks", "ext_", "surrogate", "exact", "statevector", "hidden")
    all_fields = (
        expected_top | expected_backend | expected_workload | expected_context | expected_telemetry
    )
    for name in all_fields:
        low = name.lower()
        for tok in forbidden_tokens:
            assert tok not in low, f"Forbidden hidden/oracle token {tok!r} found in ObservableState field {name!r}"


@pytest.mark.gate1
def test_seeding_streams_independent_and_deterministic() -> None:
    s1 = derive_seed(12345, "train", "stream_a")
    s2 = derive_seed(12345, "train", "stream_b")
    assert s1 != s2
    assert s1 == derive_seed(12345, "train", "stream_a")

    rng_a, rng_b = spawn_rngs(12345, 2)
    draws_a = rng_a.normal(size=100_000)
    draws_b = rng_b.normal(size=100_000)
    corr = float(np.corrcoef(draws_a, draws_b)[0, 1])
    assert abs(corr) < 0.05

    # Repeatability
    rng_a2, _ = spawn_rngs(12345, 2)
    assert np.array_equal(draws_a, rng_a2.normal(size=100_000))


@pytest.mark.gate1
def test_manifest_hash_stability_and_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    c_hash = config_hash(cfg)
    m1 = create_manifest(
        agent="ppo",
        system="S6",
        run_id="run_001",
        config_hash=c_hash,
        seed=42,
        train_seed=7,
        solver_mode="real",
        observation_mode="shot_estimated",
        privileged_reward=False,
        trace_set_hash="abc123",
        steps_or_episodes=1000,
        validation_metrics={"joint_reward": 1.23},
        selected=True,
        repo_root=REPO_ROOT,
    )
    m2 = create_manifest(
        agent="ppo",
        system="S6",
        run_id="run_001",
        config_hash=c_hash,
        seed=42,
        train_seed=7,
        solver_mode="real",
        observation_mode="shot_estimated",
        privileged_reward=False,
        trace_set_hash="abc123",
        steps_or_episodes=1000,
        validation_metrics={"joint_reward": 1.23},
        selected=True,
        repo_root=REPO_ROOT,
    )
    # Exclude created_utc when comparing deterministic hash
    m1_cmp = {k: v for k, v in m1.items() if k != "created_utc"}
    m2_cmp = {k: v for k, v in m2.items() if k != "created_utc"}
    assert sha256_json(m1_cmp) == sha256_json(m2_cmp)

    m_path = write_manifest(m1, tmp_path / "manifest.json")
    loaded = load_manifest(m_path)
    assert loaded == m1
    required_keys = {
        "agent",
        "system",
        "run_id",
        "git_hash",
        "plan_version",
        "config_hash",
        "trace_set_hash",
        "seed",
        "train_seed",
        "solver_mode",
        "observation_mode",
        "privileged_reward",
        "library_versions",
        "steps_or_episodes",
        "validation_metrics",
        "selected",
        "freeze_hash",
        "created_utc",
    }
    assert required_keys.issubset(loaded.keys())


@pytest.mark.gate1
def test_crosscutting_import_graph_and_no_global_rng() -> None:
    core_pkgs = ("core", "envs", "allocation", "quantum", "solvers", "agents", "raqo", "baselines")
    global_rng_pattern = re.compile(r"\b(?:np\.random\.(?:seed|rand|randn|randint|choice|uniform|normal)|random\.(?:seed|random|randint|choice|uniform))\b")
    for pkg in core_pkgs:
        pkg_dir = REPO_ROOT / "src" / "qrapid" / pkg
        for py_file in pkg_dir.rglob("*.py"):
            txt = py_file.read_text(encoding="utf-8")
            assert "qrapid.extensions" not in txt and "from ..extensions" not in txt, (
                f"Baseline module {py_file} must not import extensions"
            )
            assert not global_rng_pattern.search(txt), f"Global RNG call detected in {py_file}"
