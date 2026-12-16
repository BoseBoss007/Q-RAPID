"""Phase 2 acceptance gate tests (Gate 2: simulator, noise, traces, splits, and baselines)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from qrapid.baselines.policies import FixedProvisioner, HeuristicOrchestrator, RandomPolicy
from qrapid.baselines.schedulers import (
    run_scheduler_baseline,
    schedule_best_fit,
    schedule_fcfs,
    schedule_min_min,
    schedule_round_robin,
)
from qrapid.core.config import load_config
from qrapid.core.errors import ContractError
from qrapid.core.seeding import make_rng
from qrapid.core.types import BackendSpec, ChanceConfig, FeedbackMask, Job
from qrapid.envs.backends import BackendModel, estimate_option_from_state, load_catalog
from qrapid.envs.noise import (
    circuit_fidelity,
    gate_set_factor,
    routing_overhead,
    step_ou_drift,
    topology_edge_count,
    validate_provenance,
)
from qrapid.envs.qaas_sim import QaaSSimulator, _fcfs_calibration_run
from qrapid.envs.traces import generate_trace, load_trace, save_trace
from qrapid.eval.splits import (
    ALL_SPLITS,
    SCENARIO_FAMILIES,
    draw_trace_seeds,
    generate_split_configs,
    verify_split_disjointness,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_catalog() -> list[BackendSpec]:
    return load_catalog(REPO_ROOT / "configs" / "backends" / "catalog_default.yaml")


def _steady_scenario_dict(arrival_rate: float = 0.50) -> dict:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "steady.yaml").read_text(encoding="utf-8"))
    raw["params"]["arrival_rate_base"] = arrival_rate
    raw["config_id"] = "gate2_steady"
    return raw


@pytest.mark.gate2
def test_trace_roundtrip_and_hash_verification(tmp_path: Path) -> None:
    cat = _default_catalog()
    trace = generate_trace("mixed", _steady_scenario_dict(), cat, seed=101, split="train")
    out_file = save_trace(trace, tmp_path / "trace_mixed.json")
    loaded = load_trace(out_file)

    assert loaded.content_hash == trace.content_hash
    assert loaded.family == trace.family
    assert loaded.seed == trace.seed
    assert loaded.exec_noise_seed == trace.exec_noise_seed
    assert loaded.outages == trace.outages
    assert np.allclose(loaded.price_path, trace.price_path)
    assert np.allclose(loaded.ext_load, trace.ext_load)
    assert np.allclose(loaded.drift_noise, trace.drift_noise)
    assert loaded.arrivals == trace.arrivals

    # Tampering MUST trigger hash mismatch error
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    raw["seed"] = 999999
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ContractError):
        load_trace(tampered)


@pytest.mark.gate2
def test_paired_traces_identical_exogenous_events() -> None:
    cat = _default_catalog()
    scen = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "price_shock.yaml").read_text(encoding="utf-8"))
    trace = generate_trace("price_shock", scen, cat, seed=77, split="val")

    sim_a = QaaSSimulator(trace, cat)
    sim_b = QaaSSimulator(trace, cat)
    sim_a.reset()
    sim_b.reset()
    prov = FixedProvisioner(level=1)

    for _ in range(trace.price_path.shape[0]):
        assert sim_a.trace.arrivals[sim_a.now] == sim_b.trace.arrivals[sim_b.now]
        for ba, bb in zip(sim_a.backend_states(), sim_b.backend_states()):
            assert ba.available == bb.available
            assert ba.price_mult == bb.price_mult
            assert ba.ext_backlog_ticks == bb.ext_backlog_ticks
        sim_a.apply_provisioning(prov.select(sim_a.backend_states(), sim_a.queue()))
        sim_b.apply_provisioning(prov.select(sim_b.backend_states(), sim_b.queue()))
        a_fcfs = schedule_fcfs(sim_a)
        a_bf = schedule_best_fit(sim_b)
        if a_fcfs:
            sim_a.execute(a_fcfs)
        if a_bf:
            sim_b.execute(a_bf)
        sim_a.advance()
        sim_b.advance()


@pytest.mark.gate2
def test_simulator_determinism() -> None:
    cat = _default_catalog()
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    scen = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "burst.yaml").read_text(encoding="utf-8"))
    trace = generate_trace("burst", scen, cat, seed=19, split="train")

    for sched in ("fcfs", "round_robin", "best_fit", "min_min"):
        r1 = run_scheduler_baseline(sched, trace, cfg, make_rng(0), catalog=cat)
        r2 = run_scheduler_baseline(sched, trace, cfg, make_rng(0), catalog=cat)
        assert r1["tick_summaries"] == r2["tick_summaries"]
        assert r1["profit"] == r2["profit"]


@pytest.mark.gate2
def test_job_conservation_every_tick() -> None:
    cat = _default_catalog()
    for fam in SCENARIO_FAMILIES:
        scen = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / f"{fam}.yaml").read_text(encoding="utf-8"))
        trace = generate_trace(fam, scen, cat, seed=31, split="train")
        sim = QaaSSimulator(trace, cat)
        sim.reset()
        prov = FixedProvisioner(level=1)

        assert sim.total_arrived == len(sim.completed_records) + len(sim.expired_jobs) + len(sim.queue()) + sim.executing_count
        arr_sum = 0
        while not sim.done:
            sim.apply_provisioning(prov.select(sim.backend_states(), sim.queue()))
            assigns = schedule_fcfs(sim)
            if assigns:
                sim.execute(assigns)
            sm = sim.advance()
            arr_sum += sm.n_arrived
            accounted = len(sim.completed_records) + len(sim.expired_jobs) + len(sim.queue()) + sim.executing_count
            assert sim.total_arrived == accounted, f"Conservation violated at family={fam}, tick={sm.tick}"
        assert arr_sum == sim.total_arrived


@pytest.mark.gate2
def test_fidelity_formula_hand_computed() -> None:
    cat = _default_catalog()
    qpu_hifi, qpu_mid = cat[0], cat[1]  # grid (16q, cz) and heavy_hex_like (27q, ecr)
    jobs = [
        Job(1, 0, n_qubits=4, depth=40, n_1q=100, n_2q=30, shots=4000, deadline_tick=30, budget=500.0, min_fidelity=0.5, priority=1, classical_ok=False),
        Job(2, 0, n_qubits=8, depth=100, n_1q=500, n_2q=150, shots=8000, deadline_tick=40, budget=800.0, min_fidelity=0.5, priority=2, classical_ok=False),
        Job(3, 0, n_qubits=12, depth=200, n_1q=1600, n_2q=400, shots=10000, deadline_tick=50, budget=1500.0, min_fidelity=0.5, priority=3, classical_ok=False),
    ]

    for b_idx, spec in enumerate((qpu_hifi, qpu_mid)):
        model = BackendModel(spec, make_rng(b_idx))
        e_count = topology_edge_count(spec.topology, spec.n_qubits)
        d_j = e_count / (spec.n_qubits * (spec.n_qubits - 1) / 2.0)
        kappa_g = gate_set_factor(spec)
        assert kappa_g == 1.0

        for job in jobs:
            rho = 1.0 + 1.5 * (1.0 - d_j) * (job.n_qubits / spec.n_qubits)
            expected_f = (
                (1.0 - spec.p1q) ** job.n_1q
                * (1.0 - spec.p2q) ** (kappa_g * rho * job.n_2q)
                * (1.0 - spec.p_ro) ** job.n_qubits
            )
            assert abs(routing_overhead(spec.topology, job.n_qubits, spec.n_qubits) - rho) < 1e-12
            f_calc = circuit_fidelity(
                n_qubits=job.n_qubits,
                n_1q=job.n_1q,
                n_2q=job.n_2q,
                depth=job.depth,
                p1q=spec.p1q,
                p2q=spec.p2q,
                p_ro=spec.p_ro,
                rho=rho,
                kappa_g=kappa_g,
                max_depth=spec.max_depth,
            )
            assert abs(f_calc - expected_f) < 1e-12
            est = model.estimate(job, now=0, chance=ChanceConfig(enabled=False))
            assert est is not None
            assert abs(est.est_fidelity - expected_f) < 1e-12

    # Exceeding max_depth makes job ineligible
    too_deep = Job(9, 0, n_qubits=4, depth=350, n_1q=100, n_2q=50, shots=4000, deadline_tick=50, budget=500.0, min_fidelity=0.5, priority=1, classical_ok=False)
    assert BackendModel(qpu_hifi, make_rng(0)).estimate(too_deep, now=0) is None


@pytest.mark.gate2
def test_ou_drift_positive_and_recalibration_resets() -> None:
    p_base = 2e-3
    recal = 60
    p = p_base
    rng = make_rng(123)
    for t in range(1, 181):
        z = float(rng.normal(0.0, 3.0))  # large shocks
        p = step_ou_drift(p, p_base, theta=0.05, sigma=0.04, z_normal=z, tick_in_cycle=t % recal, recal_period=recal)
        assert 0.0 < p < 1.0
        if t % recal == 0:
            assert p == pytest.approx(p_base, abs=1e-12)


@pytest.mark.gate2
def test_outage_blocks_eligibility() -> None:
    cat = _default_catalog()
    scen = _steady_scenario_dict()
    scen["horizon_ticks"] = 40
    trace = generate_trace("steady", scen, cat, seed=5, split="train")
    trace.outages = [(0, 10, 20)]
    sim = QaaSSimulator(trace, cat)
    sim.reset()

    probe_job = Job(999, 0, n_qubits=4, depth=30, n_1q=80, n_2q=20, shots=4000, deadline_tick=60, budget=1000.0, min_fidelity=0.5, priority=1, classical_ok=False)

    while not sim.done:
        t = sim.now
        model0 = sim.backend_models()[0]
        est0 = model0.estimate(probe_job, t, backend_idx=0)
        if 10 <= t < 20:
            assert not model0.state.available
            assert est0 is None
        else:
            assert model0.state.available
            assert est0 is not None
        sim.advance()


@pytest.mark.gate2
def test_chance_constraint_eligibility_monotone_in_sigma() -> None:
    cat = _default_catalog()
    spec = cat[0]  # qpu_hifi
    job = Job(10, 0, n_qubits=6, depth=60, n_1q=200, n_2q=60, shots=6000, deadline_tick=20, budget=500.0, min_fidelity=0.70, priority=1, classical_ok=False)
    chance = ChanceConfig(enabled=True, tau_late=0.25, tau_fid=0.25, tau_budget=0.25)

    sigmas = [0.01, 0.05, 0.15, 0.30, 0.60, 1.20]
    p_fids: list[float] = []
    p_lates: list[float] = []
    elig_flags: list[bool] = []

    for sig in sigmas:
        model = BackendModel(spec, make_rng(0), err_rel_sigma=sig)
        model.state.queue_sigma_ticks = sig * 5.0
        est_unconstrained = model.estimate(job, now=0, chance=ChanceConfig(enabled=False))
        assert est_unconstrained is not None
        p_fids.append(est_unconstrained.p_fid)
        p_lates.append(est_unconstrained.p_late)
        est_constrained = model.estimate(job, now=0, chance=chance)
        elig_flags.append(est_constrained is not None)

    # Monotonically increasing violation probabilities as sigma grows
    assert all(p_fids[i] <= p_fids[i + 1] + 1e-12 for i in range(len(sigmas) - 1))
    assert all(p_lates[i] <= p_lates[i + 1] + 1e-12 for i in range(len(sigmas) - 1))
    # Monotonically non-increasing eligibility (True -> False transition only once)
    assert elig_flags[0] is True
    assert elig_flags[-1] is False
    for i in range(len(elig_flags) - 1):
        assert not (not elig_flags[i] and elig_flags[i + 1])


@pytest.mark.gate2
def test_calibration_steady_utilisation_and_eligibility_targets() -> None:
    cal = json.loads((REPO_ROOT / "calibration.json").read_text(encoding="utf-8"))
    sim_cal = cal["simulator_calibration"]
    assert sim_cal["status"] == "calibrated_phase_2"
    assert sim_cal["lambda_base"] is not None
    assert sim_cal["profit_scale_S_P"] is not None and sim_cal["profit_scale_S_P"] > 0.0
    assert sim_cal["E_ref"] > 0.0 and sim_cal["E_scale"] > 0.0 and sim_cal["T_ref"] > 0.0

    cat = _default_catalog()
    steady_path = REPO_ROOT / "configs" / "scenarios" / "steady.yaml"
    raw_steady = yaml.safe_load(steady_path.read_text(encoding="utf-8"))
    lam = float(raw_steady["params"]["arrival_rate_base"])

    runs = [_fcfs_calibration_run(cat, lam, seed=200 + k, steady_cfg_path=steady_path) for k in range(5)]
    mean_util = float(np.mean([r["utilisation"] for r in runs]))
    mean_elig = float(np.mean([r["eligible_frac"] for r in runs]))
    assert 0.6 <= mean_util <= 0.8, f"Steady FCFS utilisation {mean_util:.4f} outside [0.6, 0.8]"
    assert 0.7 <= mean_elig <= 0.95, f"Steady eligible arrival frac {mean_elig:.4f} outside [0.7, 0.95]"


@pytest.mark.gate2
def test_baseline_schedulers_capacity_and_accounting() -> None:
    cat = _default_catalog()
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    for fam in ("steady", "burst", "outage"):
        scen = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / f"{fam}.yaml").read_text(encoding="utf-8"))
        trace = generate_trace(fam, scen, cat, seed=42, split="train")
        for sched in ("fcfs", "round_robin", "best_fit", "min_min"):
            res = run_scheduler_baseline(sched, trace, cfg, make_rng(0), catalog=cat)
            summaries = res["tick_summaries"]
            for sm in summaries:
                assert abs(sm.profit - (sm.revenue - sm.op_cost - sm.prov_cost - sm.refund)) < 1e-9
                assert sm.busy_slot_ticks <= sm.prov_slot_ticks + 1e-9
                assert (
                    sm.n_viol_late + sm.n_viol_fid + sm.n_viol_budget
                    <= sm.n_completed
                )
            assert res["n_arrived"] == res["n_completed"] + res["n_expired"] + res["n_queued_end"] + res["n_executing_end"]


@pytest.mark.gate2
def test_split_leakage_and_locked_test_ood_splits() -> None:
    for locked in ("test", "ood_workload", "ood_topology"):
        with pytest.raises(PermissionError):
            generate_split_configs("smoke", splits=(locked,), final_unlocked=False, repo_root=REPO_ROOT)

    all_recs = generate_split_configs("standard", base_seed=0, final_unlocked=True, splits=ALL_SPLITS, repo_root=REPO_ROOT)
    trace_seeds = draw_trace_seeds(all_recs, eval_seeds_per_config=2, base_seed=0)
    verify_split_disjointness(all_recs, trace_seeds)

    # OOD workload parameters fall outside training ranges
    train_arr_scales = [r.config.params["arrival_scale"] for r in all_recs["train"]]
    ood_arr_scales = [r.config.params["arrival_scale"] for r in all_recs["ood_workload"]]
    assert min(ood_arr_scales) > max(train_arr_scales)


@pytest.mark.gate2
def test_observation_hidden_state_separation_and_feedback_mask() -> None:
    cat = _default_catalog()
    scen = _steady_scenario_dict()
    trace = generate_trace("steady", scen, cat, seed=11, split="train")

    sim_a = QaaSSimulator(trace, cat)
    sim_b = QaaSSimulator(trace, cat)
    sim_a.reset()
    sim_b.reset()

    # Mutate ONLY hidden truth on sim_b (monitor estimates remain identical)
    for m in sim_b.backend_models():
        m.state.p1q_true = 0.25
        m.state.p2q_true = 0.45
        m.state.p_ro_true = 0.35
        m.state.ext_backlog_ticks = 99.0
        m.state.price_mult = 9.9

    assert sim_a.observable_state() == sim_b.observable_state()

    # HeuristicOrchestrator and RandomPolicy consume ObservableState only
    heur = HeuristicOrchestrator()
    rand_pol = RandomPolicy(seed=0)
    obs = sim_a.observable_state()
    assert len(heur.decide(obs)) == 5
    assert rand_pol.act(obs).shape == (5,)

    # FeedbackMask disables monitor, outcome EMAs, and telemetry
    masked_sim = QaaSSimulator(trace, cat, feedback_mask=FeedbackMask(monitor=False, outcomes=False, telemetry=False))
    masked_sim.reset()
    masked_sim.advance()
    obs_m = masked_sim.observable_state()
    assert obs_m.context.sla_viol_ema == 0.0
    assert obs_m.context.util_ema == 0.0
    assert obs_m.context.deferral_ema == 0.0
    assert obs_m.context.price_trend == 0.0
    assert obs_m.telemetry.last_budget == 0
    for b_obs in obs_m.backends:
        assert b_obs.queue_est == 0.0
        assert b_obs.price_est == 1.0


@pytest.mark.gate2
def test_catalog_provenance_labels() -> None:
    for fname in ("catalog_default.yaml", "catalog_ood_topologies.yaml"):
        cat = load_catalog(REPO_ROOT / "configs" / "backends" / fname)
        assert len(cat) >= 4
        for spec in cat:
            validate_provenance(spec)
            assert all(v == "synthetic" for v in spec.provenance.values())
