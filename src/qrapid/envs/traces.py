"""Pre-generated ScenarioTrace generation, hashing, and deterministic replay (§7.8, §14.5)."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from qrapid.core.constants import HORIZON_TICKS
from qrapid.core.errors import ContractError
from qrapid.core.manifest import sha256_json
from qrapid.core.seeding import derive_seed, make_rng
from qrapid.core.types import BackendSpec, Job, ScenarioConfig
from qrapid.envs.workload import WorkloadGenerator


@dataclass
class ScenarioTrace:
    """Pre-generated exogenous events shared across all systems (§7.8, §14.5)."""

    family: str
    config_id: str
    seed: int
    split: str
    arrivals: dict[int, list[Job]]
    outages: list[tuple[int, int, int]]
    price_path: np.ndarray
    ext_load: np.ndarray
    drift_noise: np.ndarray
    exec_noise_seed: int
    content_hash: str
    scenario_params: dict[str, Any] = field(default_factory=dict)


def _trace_payload_for_hash(trace: ScenarioTrace) -> dict[str, Any]:
    arr_ser = {
        str(k): [dataclasses.asdict(job) for job in jobs]
        for k, jobs in sorted(trace.arrivals.items(), key=lambda kv: kv[0])
    }
    return {
        "family": trace.family,
        "config_id": trace.config_id,
        "seed": int(trace.seed),
        "split": trace.split,
        "arrivals": arr_ser,
        "outages": [[int(b), int(s), int(e)] for b, s, e in trace.outages],
        "price_path": np.round(trace.price_path, 12).tolist(),
        "ext_load": np.round(trace.ext_load, 12).tolist(),
        "drift_noise": np.round(trace.drift_noise, 12).tolist(),
        "exec_noise_seed": int(trace.exec_noise_seed),
        "scenario_params": trace.scenario_params,
    }


def compute_trace_hash(trace: ScenarioTrace) -> str:
    """Compute canonical SHA-256 content hash over all exogenous trace data."""
    return sha256_json(_trace_payload_for_hash(trace))


def generate_trace(
    family: str,
    config: dict[str, Any] | ScenarioConfig,
    catalog: list[BackendSpec],
    seed: int,
    split: str,
) -> ScenarioTrace:
    """Deterministically pre-generate a ScenarioTrace for paired replay (§7.8, §14.5)."""
    if isinstance(config, ScenarioConfig):
        scen = config
    else:
        scen = ScenarioConfig(
            family=str(config.get("family", family)),
            params=dict(config.get("params", {})),
            job_mix=dict(config.get("job_mix", {})),
            horizon_ticks=int(config.get("horizon_ticks", HORIZON_TICKS)),
            config_id=str(config.get("config_id", f"{family}_{seed}")),
        )

    horizon = int(scen.horizon_ticks)
    n_backends = len(catalog)
    trace_rng = make_rng(derive_seed(seed, family, scen.config_id, split, "exogenous"))
    work_rng = make_rng(derive_seed(seed, family, scen.config_id, split, "workload"))

    params = dict(scen.params)

    # Resolve scenario-specific drawn timing parameters deterministically if only ranges given
    if family in ("burst", "mixed") and "burst_start" not in params:
        b_lo, b_hi = params.get("burst_start_range", [20, 60])
        l_lo, l_hi = params.get("burst_len_range", [12, 24])
        params["burst_start"] = int(trace_rng.integers(int(b_lo), int(b_hi) + 1))
        params["burst_len"] = int(trace_rng.integers(int(l_lo), int(l_hi) + 1))

    outages: list[tuple[int, int, int]] = []
    if family in ("outage", "mixed"):
        o_lo, o_hi = params.get("outage_start_range", [20, 70])
        ol_lo, ol_hi = params.get("outage_len_range", [10, 25])
        o_start = int(params.get("outage_start", trace_rng.integers(int(o_lo), int(o_hi) + 1)))
        o_len = int(params.get("outage_len", trace_rng.integers(int(ol_lo), int(ol_hi) + 1)))
        qpu_indices = [i for i, b in enumerate(catalog) if b.kind == "qpu"]
        target_b = int(
            params.get(
                "outage_backend",
                trace_rng.choice(qpu_indices) if qpu_indices else trace_rng.integers(0, n_backends),
            )
        )
        outages.append((target_b, o_start, min(horizon, o_start + o_len)))

    # Stochastic Markov outages (MTBF/MTTR) for backends that define them
    for idx, spec in enumerate(catalog):
        if spec.mtbf_ticks and spec.mttr_ticks and spec.mtbf_ticks > 0:
            p_fail = 1.0 / float(spec.mtbf_ticks)
            p_rec = 1.0 / max(1.0, float(spec.mttr_ticks))
            down = False
            down_start = 0
            for t in range(horizon):
                if not down and trace_rng.random() < p_fail:
                    down = True
                    down_start = t
                elif down and trace_rng.random() < p_rec:
                    down = False
                    outages.append((idx, down_start, t))
            if down:
                outages.append((idx, down_start, horizon))

    # Price path: AR(1) (rho=0.9, sigma=0.03) * scheduled price shock (§8.2)
    price_path = np.ones((horizon, n_backends), dtype=np.float64)
    shock_backend_set: set[int] = set()
    shock_start = -1
    shock_end = -1
    shock_mult = 1.0
    if family == "price_shock":
        s_lo, s_hi = params.get("shock_start_range", [20, 70])
        sl_lo, sl_hi = params.get("shock_len_range", [15, 30])
        sm_lo, sm_hi = params.get("shock_mult_range", [1.5, 3.0])
        shock_start = int(params.get("shock_start", trace_rng.integers(int(s_lo), int(s_hi) + 1)))
        shock_len = int(params.get("shock_len", trace_rng.integers(int(sl_lo), int(sl_hi) + 1)))
        shock_end = min(horizon, shock_start + shock_len)
        shock_mult = float(params.get("shock_mult", trace_rng.uniform(float(sm_lo), float(sm_hi))))
        n_shock = max(1, n_backends // 2)
        chosen = trace_rng.choice(np.arange(n_backends), size=n_shock, replace=False)
        shock_backend_set = {int(x) for x in chosen}

    for j in range(n_backends):
        ar = 0.0
        for t in range(horizon):
            ar = 0.9 * ar + 0.03 * float(trace_rng.normal())
            mult = max(0.5, 1.0 + ar)
            if j in shock_backend_set and shock_start <= t < shock_end:
                mult *= shock_mult
            price_path[t, j] = mult

    # External load arriving per tick (Poisson external jobs * log-normal duration, mean = ext_dur_mean ticks) (§8.2)
    ext_load = np.zeros((horizon, n_backends), dtype=np.float64)
    ext_sigma = 0.4
    for j, spec in enumerate(catalog):
        if spec.ext_load_rate <= 0.0:
            continue
        mu_dur = math.log(max(1e-3, spec.ext_dur_mean)) - 0.5 * (ext_sigma ** 2)
        for t in range(horizon):
            n_ext = int(trace_rng.poisson(spec.ext_load_rate))
            if n_ext > 0:
                durs = trace_rng.lognormal(mean=mu_dur, sigma=ext_sigma, size=n_ext)
                ext_load[t, j] = float(np.sum(durs))

    # Drift OU normal innovations (T, M, 3)
    drift_noise = trace_rng.normal(0.0, 1.0, size=(horizon, n_backends, 3)).astype(np.float64)

    # Degradation scenario metadata
    if family in ("degradation", "mixed"):
        d_lo, d_hi = params.get("degrad_start_range", [25, 65])
        d_start = int(params.get("degrad_start", trace_rng.integers(int(d_lo), int(d_hi) + 1)))
        d_mult = float(params.get("degrad_mult", 2.5))
        qpu_indices = [i for i, b in enumerate(catalog) if b.kind == "qpu"]
        d_backend = int(params.get("degrad_backend", trace_rng.choice(qpu_indices) if qpu_indices else 0))
        params["degrad_start"] = d_start
        params["degrad_mult"] = d_mult
        params["degrad_backend"] = d_backend

    scen_resolved = ScenarioConfig(
        family=scen.family,
        params=params,
        job_mix=scen.job_mix,
        horizon_ticks=horizon,
        config_id=scen.config_id,
    )
    wgen = WorkloadGenerator(scen_resolved, work_rng, catalog=catalog)
    arrivals: dict[int, list[Job]] = {t: wgen.sample_jobs(t) for t in range(horizon)}

    trace = ScenarioTrace(
        family=family,
        config_id=scen.config_id,
        seed=int(seed),
        split=split,
        arrivals=arrivals,
        outages=outages,
        price_path=price_path,
        ext_load=ext_load,
        drift_noise=drift_noise,
        exec_noise_seed=derive_seed(seed, family, scen.config_id, split, "exec_noise"),
        content_hash="",
        scenario_params={**params, "horizon_ticks": horizon},
    )
    trace.content_hash = compute_trace_hash(trace)
    return trace


def save_trace(t: ScenarioTrace, path: str | Path) -> Path:
    """Persist ScenarioTrace to JSON with verified content hash."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = _trace_payload_for_hash(t)
    payload["content_hash"] = compute_trace_hash(t)
    out.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return out


def load_trace(path: str | Path) -> ScenarioTrace:
    """Load ScenarioTrace from JSON and verify content_hash (§14.5)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    arrivals = {
        int(k): [Job(**j_dict) for j_dict in j_list]
        for k, j_list in raw["arrivals"].items()
    }
    trace = ScenarioTrace(
        family=str(raw["family"]),
        config_id=str(raw["config_id"]),
        seed=int(raw["seed"]),
        split=str(raw["split"]),
        arrivals=arrivals,
        outages=[(int(b), int(s), int(e)) for b, s, e in raw["outages"]],
        price_path=np.asarray(raw["price_path"], dtype=np.float64),
        ext_load=np.asarray(raw["ext_load"], dtype=np.float64),
        drift_noise=np.asarray(raw["drift_noise"], dtype=np.float64),
        exec_noise_seed=int(raw["exec_noise_seed"]),
        content_hash=str(raw["content_hash"]),
        scenario_params=dict(raw.get("scenario_params", {})),
    )
    expected = compute_trace_hash(trace)
    if expected != trace.content_hash:
        raise ContractError(
            f"Trace content_hash mismatch for {path}: expected {expected}, got {trace.content_hash}"
        )
    return trace
