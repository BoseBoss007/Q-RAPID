"""Allocation objective costs, E_ref policy, and DEFER cost computation (§5.3, §14.4)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from qrapid.core.config import ObjectiveWeights
from qrapid.core.errors import ContractError
from qrapid.core.types import BackendState, Job, OptionEstimate

_DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[3] / "calibration.json"


def _validate_positive_e_ref(value: Any, *, source: str) -> float:
    """Validate that E_ref is a finite, strictly positive real number (rejecting bool/complex/None/NaN/<=0)."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ContractError(f"Invalid E_ref from {source}: expected positive float, got {value!r}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ContractError(f"Invalid E_ref from {source}: numeric overflow for {value!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ContractError(f"Invalid E_ref from {source}: expected finite > 0.0, got {val!r}")
    return val


def resolve_e_ref(defer_inputs: Mapping[str, Any] | None = None) -> float:
    """Resolve E_ref with precedence: explicit override -> calibration.json -> ContractError.

    Never hardcodes fallback values; fails fast on missing, bool, non-finite, zero, or negative inputs.
    """
    inputs = defer_inputs or {}
    has_upper = "E_ref" in inputs and inputs["E_ref"] is not None
    has_lower = "e_ref" in inputs and inputs["e_ref"] is not None
    if has_upper:
        return _validate_positive_e_ref(inputs["E_ref"], source="defer_inputs['E_ref']")
    if has_lower:
        return _validate_positive_e_ref(inputs["e_ref"], source="defer_inputs['e_ref']")

    raw_cal_path = inputs.get("calibration_path")
    cal_path = Path(raw_cal_path) if raw_cal_path is not None else _DEFAULT_CALIBRATION_PATH
    if not cal_path.exists():
        raise ContractError(f"Calibration file not found while resolving E_ref: {cal_path}")
    try:
        payload = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ContractError(f"Failed to parse calibration file {cal_path}: {exc}") from exc

    sim_cal = payload.get("simulator_calibration")
    if not isinstance(sim_cal, dict) or "E_ref" not in sim_cal:
        raise ContractError(f"Missing simulator_calibration.E_ref in {cal_path}")
    return _validate_positive_e_ref(sim_cal["E_ref"], source=f"{cal_path}:simulator_calibration.E_ref")


def compute_defer_cost(job: Job, now: int) -> float:
    """Compute DEFER cost per V2 §5.3 (>= 1.0 always)."""
    span = max(1, int(job.deadline_tick) - int(job.arrival_tick))
    age_frac = min(1.0, max(0.0, float(int(now) - int(job.arrival_tick)) / float(span)))
    prio_term = 0.5 * float(int(job.priority) - 1) / 2.0
    return float(1.0 + prio_term + 0.5 * age_frac)


def option_raw_cost(
    job: Job,
    opt: OptionEstimate,
    weights: ObjectiveWeights,
    now: int,
    e_ref: float,
    slots: int,
) -> float:
    """Compute normalised planning raw_cost for one (job, option) per V2 §5.3."""
    e_ref_val = _validate_positive_e_ref(e_ref, source="option_raw_cost(e_ref)")
    if isinstance(slots, bool) or not isinstance(slots, (int, np.integer)) or int(slots) < 1:
        raise ContractError(f"Invalid backend slots count: expected int >= 1, got {slots!r}")
    slack = max(1, int(job.deadline_tick) - int(now))
    c_hat = float(opt.client_cost) / max(1e-9, float(job.budget))
    l_hat = float(np.clip((float(opt.completion_tick) - float(now)) / float(slack), 0.0, 1.5))
    e_hat = float(opt.energy) / e_ref_val
    q_hat = 1.0 - float(opt.est_fidelity)
    p_hat = float(np.clip(float(opt.provider_profit) / max(1e-9, float(opt.client_cost)), -1.0, 1.0))
    denom_slots = max(1, int(slots))
    u_hat = float(np.clip(float(denom_slots - int(opt.free_slots_after)) / float(denom_slots), 0.0, 1.0))

    cost = float(
        weights.alpha * c_hat
        + weights.beta * l_hat
        + weights.gamma * e_hat
        + weights.delta * q_hat
        + weights.epsilon * float(opt.p_viol)
        - weights.eta * p_hat
        - weights.zeta * u_hat
    )
    if not math.isfinite(cost):
        raise ContractError(f"Non-finite option raw_cost computed: {cost!r}")
    return cost


def _extract_slots_lookup(
    defer_inputs: Mapping[str, Any],
) -> tuple[Mapping[int, int] | Sequence[int] | None, Sequence[BackendState] | None]:
    slots_map = defer_inputs.get("slots_by_backend")
    backends = defer_inputs.get("backends")
    return slots_map, backends


def raw_cost_matrix(
    options_by_job: list[list[OptionEstimate]],
    weights: ObjectiveWeights,
    now: int,
    defer_inputs: dict[str, Any] | list[Job],
) -> tuple[list[list[float]], list[float]]:
    """Compute (raw_cost, defer_cost) lists per job matching V2 §5.3 and §14.4.

    defer_inputs is typically a dict containing:
      - 'jobs': list[Job] aligned with options_by_job
      - optional 'slots_by_backend' or 'backends' for consolidation bonus Û
      - optional 'E_ref' (or 'e_ref') override; if omitted/None loads calibration.json
      - optional 'calibration_path' override for calibration JSON location
    """
    if isinstance(defer_inputs, list):
        inputs: dict[str, Any] = {"jobs": defer_inputs}
    elif isinstance(defer_inputs, Mapping):
        inputs = dict(defer_inputs)
    else:
        raise ContractError(f"defer_inputs must be dict or list[Job], got {type(defer_inputs)!r}")

    jobs = inputs.get("jobs")
    if not isinstance(jobs, Sequence) or len(jobs) != len(options_by_job):
        raise ContractError("defer_inputs['jobs'] must match options_by_job length")

    e_ref_val = resolve_e_ref(inputs)
    slots_map, backends = _extract_slots_lookup(inputs)

    raw_costs: list[list[float]] = []
    defer_costs: list[float] = []
    for job, job_opts in zip(jobs, options_by_job):
        row: list[float] = []
        for opt in job_opts:
            if slots_map is not None:
                if isinstance(slots_map, Mapping):
                    if opt.backend_idx not in slots_map:
                        raise ContractError(
                            f"Missing backend_idx={opt.backend_idx} in defer_inputs['slots_by_backend']"
                        )
                    slots = slots_map[opt.backend_idx]
                elif isinstance(slots_map, Sequence) and not isinstance(slots_map, (str, bytes)):
                    if not (0 <= opt.backend_idx < len(slots_map)):
                        raise ContractError(
                            f"backend_idx={opt.backend_idx} out of range for defer_inputs['slots_by_backend']"
                        )
                    slots = slots_map[opt.backend_idx]
                else:
                    raise ContractError(
                        f"defer_inputs['slots_by_backend'] must be Mapping or Sequence, got {type(slots_map)!r}"
                    )
            elif backends is not None:
                if not (0 <= opt.backend_idx < len(backends)):
                    raise ContractError(
                        f"backend_idx={opt.backend_idx} out of range for defer_inputs['backends']"
                    )
                slots = backends[opt.backend_idx].spec.slots
            else:
                slots = max(1, int(opt.free_slots_after) + 1)
            row.append(option_raw_cost(job, opt, weights, now, e_ref=e_ref_val, slots=slots))
        raw_costs.append(row)
        d_cost = compute_defer_cost(job, now)
        if not math.isfinite(d_cost):
            raise ContractError(f"Non-finite defer_cost computed: {d_cost!r}")
        defer_costs.append(d_cost)

    return raw_costs, defer_costs
