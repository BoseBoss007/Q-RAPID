"""Phase 4 integration test: S1, classical baselines, determinism, and M1 smoke artefacts (§20, Gate 4)."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pandas as pd
import pytest
import yaml

from experiments.run_all_benchmarks import main as run_all_main
from experiments.run_all_benchmarks import run_classical_smoke
from experiments.track_b_orchestration import CLASSICAL_TRACK_B_SYSTEMS
from qrapid.baselines.schedulers import run_classical_s1_episode, run_scheduler_baseline
from qrapid.core.config import load_config
from qrapid.core.seeding import make_rng
from qrapid.envs.backends import load_catalog
from qrapid.envs.traces import generate_trace
from qrapid.metrics.collectors import EpisodeMetrics
from qrapid.solvers import FallbackReason, SolveResult

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.gate4
def test_s1_and_all_classical_baselines_complete_smoke_trace_deterministically() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    cat = load_catalog(REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")
    scen = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "mixed.yaml").read_text(encoding="utf-8"))
    trace = generate_trace("mixed", scen, cat, seed=321, split="val")

    expected_cols = {f.name for f in fields(EpisodeMetrics)}

    s1_a = run_classical_s1_episode(trace, cfg, make_rng(0), catalog=cat)
    s1_b = run_classical_s1_episode(trace, cfg, make_rng(0), catalog=cat)
    assert isinstance(s1_a, EpisodeMetrics)
    assert set(vars(s1_a).keys()) == expected_cols
    assert s1_a.n_jobs > 0
    assert s1_a.fallback_rate == 0.0
    assert s1_a.profit == s1_b.profit
    assert s1_a.joint_reward == s1_b.joint_reward
    assert s1_a.sla_real_rate == s1_b.sla_real_rate
    assert s1_a.quantum_route_rate == 0.0

    for sched in (
        "fcfs",
        "round_robin",
        "best_fit",
        "min_min",
        "greedy_window",
        "cpsat_window",
        "cpsat_full_queue",
    ):
        em_a = run_scheduler_baseline(sched, trace, cfg, make_rng(0), catalog=cat)
        em_b = run_scheduler_baseline(sched, trace, cfg, make_rng(0), catalog=cat)
        assert isinstance(em_a, EpisodeMetrics)
        assert set(vars(em_a).keys()) == expected_cols
        assert em_a.n_jobs == s1_a.n_jobs
        assert em_a.profit == em_b.profit
        assert em_a.joint_reward == em_b.joint_reward
        assert em_a.sla_real_rate == em_b.sla_real_rate


@pytest.mark.gate4
def test_m1_classical_smoke_pipeline_outputs_csv_json_plots(tmp_path: Path) -> None:
    out_dir = run_classical_smoke(profile="smoke", seed=7, final_unlocked=False, out_dir=tmp_path / "m1_smoke")

    csv_path = out_dir / "raw" / "track_b_episodes.csv.gz"
    summary_path = out_dir / "summary" / "summary.json"
    overhead_path = out_dir / "summary" / "runtime_overhead.json"
    manifest_path = out_dir / "manifest.json"
    snapshot_path = out_dir / "config_snapshot.yaml"
    env_path = out_dir / "env_info.json"
    table_csv = out_dir / "tables" / "classical_m1_summary.csv"
    table_tex = out_dir / "tables" / "classical_m1_summary.tex"
    plot_p07_png = out_dir / "plots" / "P07_m1_classical_reward_sla.png"
    plot_p07_pdf = out_dir / "plots" / "P07_m1_classical_reward_sla.pdf"
    plot_p08_png = out_dir / "plots" / "P08_m1_classical_tradeoff.png"
    plot_p08_pdf = out_dir / "plots" / "P08_m1_classical_tradeoff.pdf"

    for p in (
        csv_path,
        summary_path,
        overhead_path,
        manifest_path,
        snapshot_path,
        env_path,
        table_csv,
        table_tex,
        plot_p07_png,
        plot_p07_pdf,
        plot_p08_png,
        plot_p08_pdf,
    ):
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty M1 artefact: {p}"

    df = pd.read_csv(csv_path)
    # 6 scenario families * 1 val config/family * 8 classical systems = 48 rows
    assert len(df) == 6 * len(CLASSICAL_TRACK_B_SYSTEMS)
    expected_cols = {f.name for f in fields(EpisodeMetrics)}
    assert expected_cols.issubset(set(df.columns))
    assert set(df["system"].unique()) == set(CLASSICAL_TRACK_B_SYSTEMS)
    assert set(df["split"].unique()) == {"val"}
    assert set(df["solver_mode"].unique()) == {"real"}
    assert set(df["privileged_reward"].unique()) == {0}

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(summary["groups"]) == len(CLASSICAL_TRACK_B_SYSTEMS)
    # F-2: deterministic summary excludes runtime telemetry; runtime_overhead.json captures it separately
    for grp in summary["groups"].values():
        assert "laptop_wall_total_s" not in grp
    overhead = json.loads(overhead_path.read_text(encoding="utf-8"))
    assert len(overhead["groups"]) == len(CLASSICAL_TRACK_B_SYSTEMS)


@pytest.mark.gate4
def test_scheduler_round_solutions_fallback_and_smoke_reproducibility(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify F-1 fallback/wall accounting in windowed baselines, F-2 smoke byte-repeatability, and F-3 --stages."""
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    cat = load_catalog(REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")
    scen = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "steady.yaml").read_text(encoding="utf-8"))
    trace = generate_trace("steady", scen, cat, seed=55, split="val")

    # F-1: successful execution records zero failure fallback, reason, and cpsat wall breakdown
    for bname in ("cpsat_window", "cpsat_full_queue", "greedy_window"):
        em_ok = run_scheduler_baseline(bname, trace, cfg, make_rng(0), catalog=cat)
        assert em_ok.fallback_rate == 0.0
        if bname == "greedy_window":
            assert FallbackReason.NONE.value in em_ok.fallback_by_reason
        else:
            assert FallbackReason.PPO_CLASSICAL_ONLY.value in em_ok.fallback_by_reason
            assert em_ok.laptop_wall_breakdown.get("cpsat", 0.0) > 0.0

    # F-1: forced CP-SAT timeout records fallback_rate == 1.0 and CPSAT_FAILED_GREEDY
    monkeypatch.setattr(
        "qrapid.baselines.schedulers.solve_cpsat",
        lambda *a, **kw: SolveResult(allocation=None, objective=None, status="TIMEOUT", wall_time_s=0.001, solver="mock"),
    )
    em_fb_win = run_scheduler_baseline("cpsat_window", trace, cfg, make_rng(0), catalog=cat)
    em_fb_full = run_scheduler_baseline("cpsat_full_queue", trace, cfg, make_rng(0), catalog=cat)
    em_gw = run_scheduler_baseline("greedy_window", trace, cfg, make_rng(0), catalog=cat)
    for em_fb in (em_fb_win, em_fb_full):
        assert em_fb.fallback_rate == 1.0
        assert FallbackReason.CPSAT_FAILED_GREEDY.value in em_fb.fallback_by_reason
        assert em_fb.laptop_wall_breakdown.get("cpsat", 0.0) > 0.0
    assert abs(em_fb_win.profit - em_gw.profit) < 1e-12
    monkeypatch.undo()

    # F-2: two identical smoke runs produce bit-identical summary.json & tables
    run_a = run_classical_smoke(profile="smoke", seed=3, out_dir=tmp_path / "run_a")
    run_b = run_classical_smoke(profile="smoke", seed=3, out_dir=tmp_path / "run_b")
    assert (run_a / "summary" / "summary.json").read_bytes() == (run_b / "summary" / "summary.json").read_bytes()
    assert (run_a / "tables" / "classical_m1_summary.csv").read_bytes() == (
        run_b / "tables" / "classical_m1_summary.csv"
    ).read_bytes()
    assert (run_a / "tables" / "classical_m1_summary.tex").read_bytes() == (
        run_b / "tables" / "classical_m1_summary.tex"
    ).read_bytes()
    assert (run_a / "config_snapshot.yaml").read_bytes() == (run_b / "config_snapshot.yaml").read_bytes()

    # F-3: selective --stages env,traces omits trackB & aggregate outputs
    st_dir = tmp_path / "stages_only"
    rc = run_all_main(["--profile", "smoke", "--stages", "env,traces", "--seed", "3", "--out", str(st_dir)])
    assert rc == 0
    assert (st_dir / "env_info.json").exists()
    assert (st_dir / "traces_manifest.json").exists()
    assert not (st_dir / "raw" / "track_b_episodes.csv.gz").exists()
    assert not (st_dir / "summary" / "summary.json").exists()
