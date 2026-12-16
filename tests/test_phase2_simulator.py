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
    run_scheduler_trace,
    schedule_best_fit,
    schedule_fcfs,
    schedule_min_min,
    schedule_round_robin,
)
from qrapid.core.config import load_config
from qrapid.core.errors import ContractError
from qrapid.core.seeding import make_rng
from qrapid.core.types import BackendSpec, ChanceConfig, FeedbackMask, Job
from qrapid.envs.backends import (
    REF_CIRCUIT_DEPTH,
    REF_CIRCUIT_N,
    REF_CIRCUIT_N1Q,
    REF_CIRCUIT_N2Q,
    REF_CIRCUIT_SHOTS,
    BackendModel,
    estimate_option_from_state,
    load_catalog,
)
from qrapid.envs.noise import (
    circuit_fidelity,
    fidelity_sigma_delta_method,
    gate_set_factor,
    routing_overhead,
    sample_realised_fidelity,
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
        t1 = run_scheduler_trace(sched, trace, cfg, make_rng(0), catalog=cat)
        t2 = run_scheduler_trace(sched, trace, cfg, make_rng(0), catalog=cat)
        assert t1["tick_summaries"] == t2["tick_summaries"]
        assert t1["profit"] == t2["profit"]

        m1 = run_scheduler_baseline(sched, trace, cfg, make_rng(0), catalog=cat)
        m2 = run_scheduler_baseline(sched, trace, cfg, make_rng(0), catalog=cat)
        assert m1.profit == m2.profit
        assert m1.joint_reward == m2.joint_reward
        assert m1.sla_real_rate == m2.sla_real_rate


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
            res = run_scheduler_trace(sched, trace, cfg, make_rng(0), catalog=cat)
            summaries = res["tick_summaries"]
            for sm in summaries:
                assert abs(sm.profit - (sm.revenue - sm.op_cost - sm.prov_cost - sm.refund)) < 1e-9
                assert sm.busy_slot_ticks <= sm.prov_slot_ticks + 1e-9
                assert (
                    sm.n_viol_late + sm.n_viol_fid + sm.n_viol_budget
                    <= sm.n_completed
                )
            assert res["n_arrived"] == res["n_completed"] + res["n_expired"] + res["n_queued_end"] + res["n_executing_end"]
            em = run_scheduler_baseline(sched, trace, cfg, make_rng(0), catalog=cat)
            assert abs(em.profit - res["profit"]) < 1e-12
            assert em.n_jobs == res["n_arrived"]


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


@pytest.mark.gate2
def test_reference_circuit_depth_100_and_obs_consistency() -> None:
    assert REF_CIRCUIT_DEPTH == 100
    assert REF_CIRCUIT_N == 6
    assert REF_CIRCUIT_N1Q == 390
    assert REF_CIRCUIT_N2Q == 105
    assert REF_CIRCUIT_N1Q + 2 * REF_CIRCUIT_N2Q == REF_CIRCUIT_N * REF_CIRCUIT_DEPTH

    cat = _default_catalog()
    for b_idx, spec in enumerate(cat):
        model = BackendModel(spec, make_rng(b_idx))
        obs = model.to_backend_obs(now_tick=0)
        rho = routing_overhead(spec.topology, REF_CIRCUIT_N, spec.n_qubits)
        kg = gate_set_factor(spec)
        expected_f = circuit_fidelity(
            n_qubits=REF_CIRCUIT_N,
            n_1q=REF_CIRCUIT_N1Q,
            n_2q=REF_CIRCUIT_N2Q,
            depth=REF_CIRCUIT_DEPTH,
            p1q=spec.p1q,
            p2q=spec.p2q,
            p_ro=spec.p_ro,
            rho=rho,
            kappa_g=kg,
            max_depth=spec.max_depth,
        )
        expected_sig = fidelity_sigma_delta_method(
            n_qubits=REF_CIRCUIT_N,
            n_1q=REF_CIRCUIT_N1Q,
            n_2q=REF_CIRCUIT_N2Q,
            depth=REF_CIRCUIT_DEPTH,
            p1q=spec.p1q,
            p2q=spec.p2q,
            p_ro=spec.p_ro,
            rho=rho,
            kappa_g=kg,
            err_rel_sigma=model.state.err_rel_sigma,
            max_depth=spec.max_depth,
        )
        expected_exec = float(REF_CIRCUIT_SHOTS) * spec.t_shot_s * (1.0 + 100.0 / 200.0)
        assert abs(obs.f_ref_est - expected_f) < 1e-12
        assert abs(obs.f_sigma - expected_sig) < 1e-12
        assert abs(obs.exec_ref - expected_exec) < 1e-12


@pytest.mark.gate2
def test_fidelity_convention_sec82_routing_and_gateset() -> None:
    # §8.2: 1-qubit exponent is n_1q (unscaled by rho); 2-qubit exponent is kappa_g * rho * n_2q
    f_no_2q_all = circuit_fidelity(
        n_qubits=4, n_1q=100, n_2q=0, depth=40, p1q=1e-3, p2q=1e-2, p_ro=1e-2, rho=1.0, kappa_g=1.0
    )
    f_no_2q_routed = circuit_fidelity(
        n_qubits=4, n_1q=100, n_2q=0, depth=40, p1q=1e-3, p2q=1e-2, p_ro=1e-2, rho=1.8, kappa_g=1.5
    )
    assert abs(f_no_2q_all - f_no_2q_routed) < 1e-12

    f_2q_native = circuit_fidelity(
        n_qubits=4, n_1q=100, n_2q=40, depth=40, p1q=1e-3, p2q=1e-2, p_ro=1e-2, rho=1.5, kappa_g=1.0
    )
    f_2q_decomp = circuit_fidelity(
        n_qubits=4, n_1q=100, n_2q=40, depth=40, p1q=1e-3, p2q=1e-2, p_ro=1e-2, rho=1.5, kappa_g=1.5
    )
    expected_native = (1.0 - 1e-3) ** 100 * (1.0 - 1e-2) ** (1.5 * 40) * (1.0 - 1e-2) ** 4
    expected_decomp = (1.0 - 1e-3) ** 100 * (1.0 - 1e-2) ** (1.5 * 1.5 * 40) * (1.0 - 1e-2) ** 4
    assert abs(f_2q_native - expected_native) < 1e-12
    assert abs(f_2q_decomp - expected_decomp) < 1e-12
    assert f_2q_decomp < f_2q_native

    # Zero-noise monitor planning estimate equals true execution fidelity (no structural bias)
    cat = _default_catalog()
    spec = cat[0]
    model = BackendModel(spec, make_rng(0), err_rel_sigma=0.0)
    job = Job(1, 0, n_qubits=6, depth=60, n_1q=200, n_2q=60, shots=4000, deadline_tick=40, budget=500.0, min_fidelity=0.5, priority=1, classical_ok=False)
    est = model.estimate(job, now=0, chance=ChanceConfig(enabled=False))
    assert est is not None
    rho = routing_overhead(spec.topology, job.n_qubits, spec.n_qubits)
    f_true = circuit_fidelity(
        n_qubits=job.n_qubits, n_1q=job.n_1q, n_2q=job.n_2q, depth=job.depth,
        p1q=model.state.p1q_true, p2q=model.state.p2q_true, p_ro=model.state.p_ro_true,
        rho=rho, kappa_g=gate_set_factor(spec), max_depth=spec.max_depth,
    )
    assert abs(est.est_fidelity - f_true) < 1e-12


@pytest.mark.gate2
def test_expiry_deadline_and_budget_boundaries() -> None:
    cat = _default_catalog()
    # Keep only qpu_hifi (t_shot=0.01s, price_per_s=1.60) so nominal cost & exec time are exact
    spec = cat[0]
    scen = _steady_scenario_dict(arrival_rate=0.0)
    scen["horizon_ticks"] = 10

    # Case 1: Deadline boundary — nominal_exec_s = 10000 * 0.01 * 1.5 = 150s = 2.5 ticks
    # nominal_cost = 150 * 1.60 = 240.0
    job_deadline = Job(10, 0, n_qubits=4, depth=100, n_1q=200, n_2q=100, shots=10000, deadline_tick=4, budget=300.0, min_fidelity=0.3, priority=1, classical_ok=False)
    tr1 = generate_trace("steady", scen, [spec], seed=1, split="train")
    tr1.arrivals = {t: ([job_deadline] if t == 0 else []) for t in range(10)}
    sim1 = QaaSSimulator(tr1, [spec])
    sim1.reset()
    sm0 = sim1.advance()  # next_tick = 1: 1 + 2.5 = 3.5 <= 4 -> still queued
    assert sm0.n_expired == 0 and len(sim1.queue()) == 1
    sm1 = sim1.advance()  # next_tick = 2: 2 + 2.5 = 4.5 > 4 -> expires here
    assert sm1.n_expired == 1 and sm1.n_viol_expired == 1
    assert sm1.revenue == 0.0 and sm1.refund == 0.0 and len(sim1.queue()) == 0

    # Case 2: Under-budget boundary — 0.8 * nominal_cost (192 < 240) expires immediately even if > 0.5 * nominal
    job_under = Job(11, 0, n_qubits=4, depth=100, n_1q=200, n_2q=100, shots=10000, deadline_tick=50, budget=192.0, min_fidelity=0.3, priority=1, classical_ok=False)
    tr2 = generate_trace("steady", scen, [spec], seed=2, split="train")
    tr2.arrivals = {t: ([job_under] if t == 0 else []) for t in range(10)}
    sim2 = QaaSSimulator(tr2, [spec])
    sim2.reset()
    sm_u = sim2.advance()
    assert sm_u.n_expired == 1 and sm_u.n_viol_expired == 1 and len(sim2.queue()) == 0

    # Case 3: Temporary price shock does NOT spuriously expire a nominally affordable job (budget=280 > 240)
    job_shock = Job(12, 0, n_qubits=4, depth=100, n_1q=200, n_2q=100, shots=10000, deadline_tick=10, budget=280.0, min_fidelity=0.3, priority=1, classical_ok=False)
    tr3 = generate_trace("steady", scen, [spec], seed=3, split="train")
    tr3.arrivals = {t: ([job_shock] if t == 0 else []) for t in range(10)}
    tr3.price_path[:3, 0] = 2.0  # temporary 2x shock for ticks 0..2
    tr3.price_path[3:, 0] = 1.0
    sim3 = QaaSSimulator(tr3, [spec])
    sim3.reset()
    for _ in range(3):
        sm_s = sim3.advance()
        assert sm_s.n_expired == 0
    assert len(sim3.queue()) == 1


@pytest.mark.gate2
def test_external_workload_multi_slot_no_double_count_and_lag() -> None:
    cat = _default_catalog()
    spec_2slot = cat[1]  # qpu_mid (slots=2)
    assert spec_2slot.slots == 2
    scen = _steady_scenario_dict(arrival_rate=0.0)
    scen["horizon_ticks"] = 30
    tr = generate_trace("steady", scen, [spec_2slot], seed=4, split="train")
    tr.arrivals = {t: [] for t in range(30)}
    tr.ext_load[:] = 0.0
    tr.ext_load[0, 0] = 2.0  # 2 slot-ticks arriving at tick 0 -> 1.0 tick on each of the 2 slots

    model = BackendModel(spec_2slot, make_rng(0))
    model.step(0, tr, 0)
    # 1-tick lag: at tick 0, monitor queue_est_ticks reflects tick-before-0 (0.0), while hidden _ext_slot_free_at is [1.0, 1.0]
    assert model.state.queue_est_ticks == 0.0
    assert model.to_backend_obs(0).free_slots_frac == 1.0  # hidden ext load does NOT leak into free_slots_frac

    # ext_dur_mean=0.60, ext_load=2.0 -> 3 chunks of 2/3 across 2 slots -> _ext_slot_free_at = [4/3, 2/3]
    # Short j1 starts on slot 1 at 2/3 and finishes before 4/3, so j2 reuses slot 1 at rec1.end_tick without double-counting ext load
    j1 = Job(1, 0, n_qubits=4, depth=20, n_1q=40, n_2q=20, shots=2000, deadline_tick=20, budget=500.0, min_fidelity=0.3, priority=1, classical_ok=False)
    j2 = Job(2, 0, n_qubits=4, depth=20, n_1q=40, n_2q=20, shots=2000, deadline_tick=20, budget=500.0, min_fidelity=0.3, priority=1, classical_ok=False)
    rec1 = model.commit(j1, start=0.0, noise_seed=10)
    rec2 = model.commit(j2, start=0.0, noise_seed=11)
    assert rec1.start_tick == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert rec2.start_tick == pytest.approx(min(rec1.end_tick, 4.0 / 3.0), abs=1e-12)

    # With a longer job occupying slot 1 past 4/3, the second concurrent job takes slot 0 at exactly 4/3
    model_long = BackendModel(spec_2slot, make_rng(0))
    model_long.step(0, tr, 0)
    j_long = Job(10, 0, n_qubits=4, depth=100, n_1q=200, n_2q=100, shots=20000, deadline_tick=30, budget=500.0, min_fidelity=0.3, priority=1, classical_ok=False)
    rec_l1 = model_long.commit(j_long, start=0.0, noise_seed=10)
    rec_l2 = model_long.commit(j2, start=0.0, noise_seed=11)
    assert rec_l1.start_tick == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert rec_l1.end_tick > 4.0 / 3.0
    assert rec_l2.start_tick == pytest.approx(4.0 / 3.0, abs=1e-12)

    # Sequential job on slot at start=1.0 queues behind min(slot_free_at) WITHOUT double-adding ext_backlog_ticks
    j3 = Job(3, 1, n_qubits=4, depth=20, n_1q=40, n_2q=20, shots=2000, deadline_tick=20, budget=500.0, min_fidelity=0.3, priority=1, classical_ok=False)
    model.step(1, tr, 0)
    # Monitor at tick 1 sees lagged wait from tick 0
    assert model.state.queue_est_ticks > 0.0
    expected_start_j3 = max(1.0, min(max(model.state.slot_free_at[s], model._ext_slot_free_at[s]) for s in range(2)))
    rec3 = model.commit(j3, start=1.0, noise_seed=12)
    assert rec3.start_tick == pytest.approx(expected_start_j3, abs=1e-12)

    # Heavy external load drains at spec.slots=2.0 slot-ticks/tick and recovers cleanly to 0
    tr_heavy = generate_trace("steady", scen, [spec_2slot], seed=5, split="train")
    tr_heavy.ext_load[:10, 0] = 4.0  # 2x slot capacity for 10 ticks -> net +2.0/tick = +1.0 tick/slot/tick
    tr_heavy.ext_load[10:, 0] = 0.0
    m_heavy = BackendModel(spec_2slot, make_rng(1))
    for t in range(30):
        m_heavy.step(t, tr_heavy, 0)
        assert m_heavy.state.ext_backlog_ticks >= 0.0
    assert m_heavy.state.ext_backlog_ticks == pytest.approx(0.0, abs=1e-12)


@pytest.mark.gate2
def test_dispatch_rejection_invalid_assignments() -> None:
    cat = _default_catalog()
    scen = _steady_scenario_dict(arrival_rate=0.0)
    scen["horizon_ticks"] = 10
    trace = generate_trace("steady", scen, cat, seed=9, split="train")

    j_big_q = Job(1, 0, n_qubits=20, depth=50, n_1q=500, n_2q=200, shots=2000, deadline_tick=30, budget=2000.0, min_fidelity=0.3, priority=1, classical_ok=False)
    j_deep = Job(2, 0, n_qubits=4, depth=350, n_1q=700, n_2q=300, shots=2000, deadline_tick=30, budget=2000.0, min_fidelity=0.3, priority=1, classical_ok=False)
    j_q_only = Job(3, 0, n_qubits=4, depth=30, n_1q=80, n_2q=20, shots=2000, deadline_tick=30, budget=2000.0, min_fidelity=0.3, priority=1, classical_ok=False)
    j_extra = Job(4, 0, n_qubits=4, depth=30, n_1q=80, n_2q=20, shots=2000, deadline_tick=30, budget=2000.0, min_fidelity=0.3, priority=1, classical_ok=False)
    j_not_in_q = Job(99, 0, n_qubits=4, depth=30, n_1q=80, n_2q=20, shots=2000, deadline_tick=30, budget=2000.0, min_fidelity=0.3, priority=1, classical_ok=False)

    trace.arrivals = {t: ([j_big_q, j_deep, j_q_only, j_extra] if t == 0 else []) for t in range(10)}
    sim = QaaSSimulator(trace, cat)
    sim.reset()
    sim.apply_provisioning(np.array([True, True, True, True]))

    # Out-of-range backend
    with pytest.raises(ContractError):
        sim.execute([(j_q_only, -1)])
    with pytest.raises(ContractError):
        sim.execute([(j_q_only, 99)])
    # Job not in queue / duplicate job
    with pytest.raises(ContractError):
        sim.execute([(j_not_in_q, 0)])
    with pytest.raises(ContractError):
        sim.execute([(j_q_only, 1), (j_q_only, 1)])
    # Incompatible qubits (20q on 16q qpu_hifi)
    with pytest.raises(ContractError):
        sim.execute([(j_big_q, 0)])
    # Incompatible max_depth (350 > 300 on qpu_hifi)
    with pytest.raises(ContractError):
        sim.execute([(j_deep, 0)])
    # Non-classical job on hpc_classical
    with pytest.raises(ContractError):
        sim.execute([(j_q_only, 3)])
    # Exceeding slot capacity (2 jobs on 1-slot qpu_hifi)
    with pytest.raises(ContractError):
        sim.execute([(j_q_only, 0), (j_extra, 0)])
    # Unprovisioned backend
    sim.apply_provisioning(np.array([False, True, True, True]))
    with pytest.raises(ContractError):
        sim.execute([(j_q_only, 0)])
    # Unavailable (outage) backend
    sim.apply_provisioning(np.array([True, True, True, True]))
    sim.backend_models()[0].state.available = False
    with pytest.raises(ContractError):
        sim.execute([(j_q_only, 0)])


@pytest.mark.gate2
def test_chance_constraint_prediction_vs_realised_calibration() -> None:
    cat = _default_catalog()
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    scen = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "mixed.yaml").read_text(encoding="utf-8"))

    def _run_batch(chance_cfg: ChanceConfig) -> tuple[float, float, float, int]:
        preds: list[float] = []
        reals: list[int] = []
        for s in range(1000, 1020):  # 20 independent traces
            tr = generate_trace("mixed", scen, cat, seed=s, split="val")
            sim = QaaSSimulator(
                tr, cat, refund_fraction=cfg.refund_fraction, energy_price=cfg.energy_price, chance=chance_cfg
            )
            sim.reset()
            prov = FixedProvisioner(level=1)
            while not sim.done:
                sim.apply_provisioning(prov.select(sim.backend_states(), sim.queue()))
                assigns = schedule_fcfs(sim)
                if assigns:
                    sim.execute(assigns)
                sm = sim.advance()
                for p_v, y_v in sm.brier_terms:
                    preds.append(p_v)
                    reals.append(y_v)
        p_arr = np.asarray(preds, dtype=np.float64)
        y_arr = np.asarray(reals, dtype=np.float64)
        brier = float(np.mean((p_arr - y_arr) ** 2))
        return float(np.mean(p_arr)), float(np.mean(y_arr)), brier, len(reals)

    pred_c, real_c, brier_c, n_c = _run_batch(ChanceConfig(enabled=True, tau_late=0.25, tau_fid=0.25, tau_budget=0.25))
    pred_u, real_u, brier_u, n_u = _run_batch(ChanceConfig(enabled=False))

    assert n_c >= 500 and n_u >= 500
    assert brier_c < 0.25
    # Chance constraints filter high-risk options, reducing realised violation rate among dispatched jobs
    assert real_c < real_u
    assert pred_c < pred_u


@pytest.mark.gate2
def test_finite_shot_fidelity_uncertainty_sla_effect() -> None:
    # With f_true just above min_fidelity, smaller shot counts increase variance and shot-induced SLA failures
    f_true = 0.66
    f_min = 0.65
    n_trials = 500
    variances: list[float] = []
    viol_rates: list[float] = []

    for shots in (100, 1000, 10000):
        rng = make_rng(42 + shots)
        draws = np.array([sample_realised_fidelity(f_true, shots, rng) for _ in range(n_trials)], dtype=np.float64)
        emp_var = float(np.var(draws, ddof=1))
        theo_var = f_true * (1.0 - f_true) / float(shots)
        assert abs(emp_var - theo_var) < 0.35 * theo_var + 1e-4
        variances.append(emp_var)
        viol_rates.append(float(np.mean(draws < f_min)))

    # Variance and shot-induced violation rate strictly decrease as shots grow 100 -> 1000 -> 10000
    assert variances[0] > variances[1] > variances[2]
    assert viol_rates[0] > viol_rates[1] >= viol_rates[2]
    assert viol_rates[0] > 0.15  # substantial violation risk at 100 shots despite f_true > f_min
