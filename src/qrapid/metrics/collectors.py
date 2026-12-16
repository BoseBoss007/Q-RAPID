"""EpisodeMetrics, SolverMetrics, calibration scale loading, and reward aggregation (§5.5, §14.12)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from qrapid.core.errors import ContractError
from qrapid.core.types import RewardConfig, RoundSolution
from qrapid.envs.qaas_sim import TickSummary
from qrapid.metrics.stats import brier

_DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[3] / "calibration.json"


@dataclass
class EpisodeMetrics:
    """Per-episode metrics covering all 35 §14.12 fields plus 10 §14.1 provenance columns (D-4)."""

    # 35 required V2 §14.12 metric fields
    n_jobs: int
    sla_real_rate: float
    sla_pred_mean: float
    brier_p_viol: float
    client_cost_net_mean: float
    latency_norm_mean: float
    quality_loss_mean: float
    deferral_rate: float
    expiry_rate: float
    viol_late: int
    viol_fid: int
    viol_budget: int
    viol_expired: int
    revenue: float
    op_cost: float
    prov_cost: float
    refund: float
    profit: float
    utilisation: float
    energy: float
    joint_reward: float
    quantum_route_rate: float
    fallback_rate: float
    fallback_by_reason: dict[str, int]
    q_feasible_rate: float | None
    p_alloc_feas_mean: float | None
    p_qubo_consistent_mean: float | None
    norm_gap_vs_oracle_mean: float | None
    gap_vs_greedy_mean: float | None
    circuits_evals_mean: float
    n_2q_mean: float
    depth_mean: float
    modelled_latency_mean_s: float
    laptop_wall_total_s: float
    laptop_wall_breakdown: dict[str, float]
    # 10 §14.1 provenance metadata columns (nullable / safe defaults)
    system: str | None = None
    split: str | None = None
    config_id: str | None = None
    seed: int | None = None
    train_seed: int | None = None
    solver_mode: Literal["real", "surrogate"] = "real"
    observation_mode: Literal["shot_estimated", "exact_sim"] = "shot_estimated"
    privileged_reward: int = 0
    git_hash: str | None = None
    config_hash: str | None = None


@dataclass
class SolverMetrics:
    """Per-instance solver metrics row for Track A (§14.12)."""

    n_qubits: int
    budget_level: int
    feasible_found: bool
    norm_gap: float | None
    gap_vs_greedy: float | None
    p_alloc_feas: float | None
    p_qubo_consistent: float | None
    expected_energy_norm: float | None
    n_evals: int
    shots: int
    depth: int
    n_1q: int
    n_2q: int
    modelled_latency_s: float
    laptop_wall_s: float
    fallback_reason: str
    converged: bool
    timed_out: bool
    extra: dict[str, Any] = field(default_factory=dict)


def _validate_pos_scale(value: Any, *, name: str) -> float:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ContractError(f"Invalid calibration scale {name}: expected positive real, got {value!r}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ContractError(f"Calibration scale {name} overflows float64: {value!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ContractError(f"Invalid calibration scale {name}: must be finite > 0, got {val!r}")
    return val


def load_reward_scales(
    *,
    calibration_path: Path | str | None = None,
    profit_scale_s_p: float | None = None,
    e_scale: float | None = None,
    t_ref: float | None = None,
) -> tuple[float, float, float]:
    """Load and validate (profit_scale_S_P, E_scale, T_ref) from calibration.json or overrides (D-3)."""
    need_file = profit_scale_s_p is None or e_scale is None or t_ref is None
    sim_cal: Mapping[str, Any] = {}
    if need_file:
        cal_path = Path(calibration_path) if calibration_path is not None else _DEFAULT_CALIBRATION_PATH
        if not cal_path.exists():
            raise ContractError(f"Calibration file not found: {cal_path}")
        try:
            payload = json.loads(cal_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ContractError(f"Failed to parse calibration JSON {cal_path}: {exc}") from exc
        raw_sim = payload.get("simulator_calibration")
        if not isinstance(raw_sim, Mapping):
            raise ContractError(f"Missing simulator_calibration block in {cal_path}")
        sim_cal = raw_sim

    sp_raw = profit_scale_s_p if profit_scale_s_p is not None else sim_cal.get("profit_scale_S_P")
    es_raw = e_scale if e_scale is not None else sim_cal.get("E_scale")
    tr_raw = t_ref if t_ref is not None else sim_cal.get("T_ref")

    sp_val = _validate_pos_scale(sp_raw, name="profit_scale_S_P")
    es_val = _validate_pos_scale(es_raw, name="E_scale")
    tr_val = _validate_pos_scale(tr_raw, name="T_ref")
    return sp_val, es_val, tr_val


def compute_joint_reward_tick(
    summary: TickSummary,
    reward_cfg: RewardConfig,
    *,
    s_p: float,
    e_scale: float,
    t_ref: float,
) -> float:
    """Compute clipped single-tick joint reward r_t per V2 §5.5 and D-3."""
    sp_eff = _validate_pos_scale(s_p, name="s_p") * _validate_pos_scale(
        reward_cfg.profit_scale, name="reward_cfg.profit_scale"
    )
    es_val = _validate_pos_scale(e_scale, name="e_scale")
    tr_val = _validate_pos_scale(t_ref, name="t_ref")

    n_comp = int(summary.n_completed)
    n_viol = int(summary.n_viol_late + summary.n_viol_fid + summary.n_viol_budget + summary.n_viol_expired)
    n_resolved = n_comp + int(summary.n_viol_expired)

    if n_resolved > 0:
        if n_comp > 0:
            c_net = float(summary.client_cost_net_sum) / float(n_comp)
            lat = float(summary.latency_norm_sum) / float(n_comp)
            qual = float(summary.quality_loss_sum) / float(n_comp)
        else:
            c_net = 0.0
            lat = 0.0
            qual = 0.0
        v_t = float(n_viol) / float(n_resolved)
        r_c = -(
            float(reward_cfg.w_c) * c_net
            + float(reward_cfg.w_l) * lat
            + float(reward_cfg.w_s) * v_t
            + float(reward_cfg.w_q) * qual
        )
    else:
        r_c = 0.0

    p_tilde = float(
        np.clip(
            float(summary.profit) / sp_eff,
            -float(reward_cfg.profit_clip),
            float(reward_cfg.profit_clip),
        )
    )
    u_hat = (
        min(1.0, float(summary.busy_slot_ticks) / float(summary.prov_slot_ticks))
        if float(summary.prov_slot_ticks) > 0.0
        else 0.0
    )
    e_hat = float(summary.energy_sum) / es_val
    t_opt_hat = min(1.0, float(summary.opt_latency_ticks) / tr_val)

    r_p = (
        float(reward_cfg.w_p) * p_tilde
        + float(reward_cfg.w_u) * u_hat
        - float(reward_cfg.w_e) * e_hat
        - float(reward_cfg.w_o) * t_opt_hat
    )

    lam = float(reward_cfg.lam)
    r_raw = lam * r_p + (1.0 - lam) * r_c
    return float(np.clip(r_raw, -float(reward_cfg.clip), float(reward_cfg.clip)))


def summarize_episode(
    summaries: Sequence[TickSummary],
    reward_cfg: RewardConfig,
    *,
    n_arrived_total: int,
    round_solutions: Sequence[RoundSolution] = (),
    laptop_wall_total_s: float = 0.0,
    laptop_wall_breakdown: Mapping[str, float] | None = None,
    calibration_path: Path | str | None = None,
    profit_scale_s_p: float | None = None,
    e_scale: float | None = None,
    t_ref: float | None = None,
    system: str | None = None,
    split: str | None = None,
    config_id: str | None = None,
    seed: int | None = None,
    train_seed: int | None = None,
    solver_mode: Literal["real", "surrogate"] = "real",
    observation_mode: Literal["shot_estimated", "exact_sim"] = "shot_estimated",
    privileged_reward: int = 0,
    git_hash: str | None = None,
    config_hash: str | None = None,
) -> EpisodeMetrics:
    """Aggregate tick summaries and round solutions into a complete EpisodeMetrics dataclass."""
    sp_val, es_val, tr_val = load_reward_scales(
        calibration_path=calibration_path,
        profit_scale_s_p=profit_scale_s_p,
        e_scale=e_scale,
        t_ref=t_ref,
    )

    n_comp = int(sum(s.n_completed for s in summaries))
    n_exp = int(sum(s.n_expired for s in summaries))
    n_resolved = n_comp + n_exp
    n_jobs = int(n_arrived_total)

    viol_late = int(sum(s.n_viol_late for s in summaries))
    viol_fid = int(sum(s.n_viol_fid for s in summaries))
    viol_budget = int(sum(s.n_viol_budget for s in summaries))
    viol_expired = int(sum(s.n_viol_expired for s in summaries))

    sla_real_rate = float(sum(s.sla_real_sum for s in summaries)) / float(max(1, n_resolved))
    sla_pred_mean = float(sum(s.sla_pred_sum for s in summaries)) / float(max(1, n_comp))

    all_brier = [term for s in summaries for term in s.brier_terms]
    if all_brier:
        p_arr = [t[0] for t in all_brier]
        y_arr = [t[1] for t in all_brier]
        brier_val = brier(p_arr, y_arr)
    else:
        brier_val = 0.0

    client_cost_net_mean = (
        float(sum(s.client_cost_net_sum for s in summaries)) / float(n_comp) if n_comp > 0 else 0.0
    )
    latency_norm_mean = (
        float(sum(s.latency_norm_sum for s in summaries)) / float(n_comp) if n_comp > 0 else 0.0
    )
    quality_loss_mean = (
        float(sum(s.quality_loss_sum for s in summaries)) / float(n_comp) if n_comp > 0 else 0.0
    )

    deferral_rate = (
        float(sum(s.n_deferred for s in summaries))
        / float(max(1, sum(s.n_deferred + s.n_completed for s in summaries)))
    )
    expiry_rate = float(n_exp) / float(max(1, n_jobs))

    revenue = float(sum(s.revenue for s in summaries))
    op_cost = float(sum(s.op_cost for s in summaries))
    prov_cost = float(sum(s.prov_cost for s in summaries))
    refund = float(sum(s.refund for s in summaries))
    profit = float(sum(s.profit for s in summaries))
    energy = float(sum(s.energy_sum for s in summaries))
    busy_sum = float(sum(s.busy_slot_ticks for s in summaries))
    prov_sum = float(sum(s.prov_slot_ticks for s in summaries))
    utilisation = float(min(1.0, busy_sum / prov_sum)) if prov_sum > 0.0 else 0.0

    if summaries:
        tick_rewards = [
            compute_joint_reward_tick(s, reward_cfg, s_p=sp_val, e_scale=es_val, t_ref=tr_val)
            for s in summaries
        ]
        joint_reward = float(np.mean(tick_rewards))
    else:
        joint_reward = 0.0

    n_rounds = len(round_solutions)
    if n_rounds > 0:
        q_routes = sum(1 for r in round_solutions if r.n_qubits > 0 or r.solver_used == "vqe")
        quantum_route_rate = float(q_routes) / float(n_rounds)
        fb_counts: dict[str, int] = {}
        n_fallbacks = 0
        for r in round_solutions:
            fb_counts[r.fallback_reason] = fb_counts.get(r.fallback_reason, 0) + 1
            if r.fallback_reason not in ("none", "ppo_classical_only"):
                n_fallbacks += 1
        fallback_rate = float(n_fallbacks) / float(n_rounds)

        q_cands = [r.quantum_candidate_feasible for r in round_solutions if r.quantum_candidate_feasible is not None]
        q_feasible_rate = float(np.mean([1.0 if x else 0.0 for x in q_cands])) if q_cands else None
        p_feas_vals = [float(r.p_alloc_feas) for r in round_solutions if r.p_alloc_feas is not None]
        p_alloc_feas_mean = float(np.mean(p_feas_vals)) if p_feas_vals else None
        p_cons_vals = [float(r.p_qubo_consistent) for r in round_solutions if r.p_qubo_consistent is not None]
        p_qubo_consistent_mean = float(np.mean(p_cons_vals)) if p_cons_vals else None

        oracle_gaps: list[float] = []
        greedy_gaps: list[float] = []
        for r in round_solutions:
            n_j = max(1, len(r.allocation.assign))
            if r.oracle_objective is not None:
                oracle_gaps.append((r.allocation.objective - float(r.oracle_objective)) / float(n_j))
            if r.greedy_objective is not None:
                greedy_gaps.append((float(r.greedy_objective) - r.allocation.objective) / float(n_j))

        norm_gap_vs_oracle_mean = float(np.mean(oracle_gaps)) if oracle_gaps else None
        gap_vs_greedy_mean = float(np.mean(greedy_gaps)) if greedy_gaps else None
        circuits_evals_mean = float(np.mean([r.n_circuit_evals for r in round_solutions]))
        n_2q_mean = float(np.mean([r.n_2q for r in round_solutions]))
        depth_mean = float(np.mean([r.depth for r in round_solutions]))
        modelled_latency_mean_s = float(np.mean([r.modelled_latency_s for r in round_solutions]))

        agg_wall: dict[str, float] = dict(laptop_wall_breakdown or {})
        if not agg_wall:
            keys = ("instance", "qubo", "design", "vqe", "decode", "cpsat", "total")
            agg_wall = {k: float(sum(float(r.laptop_wall_s.get(k, 0.0)) for r in round_solutions)) for k in keys}
    else:
        quantum_route_rate = 0.0
        fallback_rate = 0.0
        fb_counts = {}
        q_feasible_rate = None
        p_alloc_feas_mean = None
        p_qubo_consistent_mean = None
        norm_gap_vs_oracle_mean = None
        gap_vs_greedy_mean = None
        circuits_evals_mean = 0.0
        n_2q_mean = 0.0
        depth_mean = 0.0
        modelled_latency_mean_s = float(np.mean([s.opt_latency_ticks * 60.0 for s in summaries])) if summaries else 0.0
        agg_wall = dict(laptop_wall_breakdown or {"total": float(laptop_wall_total_s)})

    return EpisodeMetrics(
        n_jobs=n_jobs,
        sla_real_rate=sla_real_rate,
        sla_pred_mean=sla_pred_mean,
        brier_p_viol=brier_val,
        client_cost_net_mean=client_cost_net_mean,
        latency_norm_mean=latency_norm_mean,
        quality_loss_mean=quality_loss_mean,
        deferral_rate=deferral_rate,
        expiry_rate=expiry_rate,
        viol_late=viol_late,
        viol_fid=viol_fid,
        viol_budget=viol_budget,
        viol_expired=viol_expired,
        revenue=revenue,
        op_cost=op_cost,
        prov_cost=prov_cost,
        refund=refund,
        profit=profit,
        utilisation=utilisation,
        energy=energy,
        joint_reward=joint_reward,
        quantum_route_rate=quantum_route_rate,
        fallback_rate=fallback_rate,
        fallback_by_reason=fb_counts,
        q_feasible_rate=q_feasible_rate,
        p_alloc_feas_mean=p_alloc_feas_mean,
        p_qubo_consistent_mean=p_qubo_consistent_mean,
        norm_gap_vs_oracle_mean=norm_gap_vs_oracle_mean,
        gap_vs_greedy_mean=gap_vs_greedy_mean,
        circuits_evals_mean=circuits_evals_mean,
        n_2q_mean=n_2q_mean,
        depth_mean=depth_mean,
        modelled_latency_mean_s=modelled_latency_mean_s,
        laptop_wall_total_s=float(laptop_wall_total_s),
        laptop_wall_breakdown=agg_wall,
        system=system,
        split=split,
        config_id=config_id,
        seed=seed,
        train_seed=train_seed,
        solver_mode=solver_mode,
        observation_mode=observation_mode,
        privileged_reward=int(privileged_reward),
        git_hash=git_hash,
        config_hash=config_hash,
    )


def episode_metrics_to_row(m: EpisodeMetrics) -> dict[str, Any]:
    """Serialise EpisodeMetrics to a flat tabular row dict for CSV/Parquet export."""
    row = asdict(m)
    row["fallback_by_reason"] = json.dumps(m.fallback_by_reason, sort_keys=True)
    row["laptop_wall_breakdown"] = json.dumps(m.laptop_wall_breakdown, sort_keys=True)
    return row
