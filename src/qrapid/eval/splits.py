"""Train/validation/test/OOD configuration splits and leakage prevention (§16.1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from qrapid.core.constants import HORIZON_TICKS
from qrapid.core.errors import ContractError
from qrapid.core.manifest import sha256_json
from qrapid.core.seeding import derive_seed, make_rng
from qrapid.core.types import ScenarioConfig

SplitName = Literal["train", "val", "test", "ood_workload", "ood_topology"]
ALL_SPLITS: tuple[SplitName, ...] = ("train", "val", "test", "ood_workload", "ood_topology")
LOCKED_SPLITS: frozenset[str] = frozenset({"test", "ood_workload", "ood_topology"})
SCENARIO_FAMILIES: tuple[str, ...] = ("steady", "burst", "degradation", "outage", "price_shock", "mixed")


@dataclass(frozen=True)
class SplitConfigRecord:
    """One drawn scenario configuration bound to a single split (§16.1)."""

    split: SplitName
    family: str
    config_id: str
    seed: int
    config: ScenarioConfig
    config_hash: str


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _draw_single_config(
    split: SplitName,
    family: str,
    idx: int,
    base_scen: dict[str, Any],
    split_spec: dict[str, Any],
    base_seed: int,
) -> SplitConfigRecord:
    seed_offset = int(split_spec["seed_offset"])
    cfg_seed = derive_seed(base_seed, split, family, idx, seed_offset)
    rng = make_rng(cfg_seed)

    params = dict(base_scen.get("params", {}))
    job_mix = dict(base_scen.get("job_mix", {}))
    horizon = int(base_scen.get("horizon_ticks", HORIZON_TICKS))

    arr_lo, arr_hi = split_spec["arrival_scale_range"]
    params["arrival_scale"] = float(rng.uniform(float(arr_lo), float(arr_hi)))

    if family in ("burst", "mixed"):
        b_lo, b_hi = split_spec["burst_mult_range"]
        params["burst_mult"] = float(rng.uniform(float(b_lo), float(b_hi)))
        bs_lo, bs_hi = params.get("burst_start_range", [20, 60])
        bl_lo, bl_hi = params.get("burst_len_range", [12, 24])
        params["burst_start"] = int(rng.integers(int(bs_lo), int(bs_hi) + 1))
        params["burst_len"] = int(rng.integers(int(bl_lo), int(bl_hi) + 1))

    if family in ("degradation", "mixed"):
        d_lo, d_hi = split_spec["degrad_mult_range"]
        params["degrad_mult"] = float(rng.uniform(float(d_lo), float(d_hi)))
        ds_lo, ds_hi = params.get("degrad_start_range", [25, 65])
        params["degrad_start"] = int(rng.integers(int(ds_lo), int(ds_hi) + 1))

    if family in ("outage", "mixed"):
        os_lo, os_hi = params.get("outage_start_range", [20, 70])
        ol_lo, ol_hi = params.get("outage_len_range", [10, 25])
        params["outage_start"] = int(rng.integers(int(os_lo), int(os_hi) + 1))
        params["outage_len"] = int(rng.integers(int(ol_lo), int(ol_hi) + 1))

    if family == "price_shock":
        p_lo, p_hi = split_spec["price_mult_range"]
        params["shock_mult"] = float(rng.uniform(float(p_lo), float(p_hi)))
        ss_lo, ss_hi = params.get("shock_start_range", [20, 70])
        sl_lo, sl_hi = params.get("shock_len_range", [15, 30])
        params["shock_start"] = int(rng.integers(int(ss_lo), int(ss_hi) + 1))
        params["shock_len"] = int(rng.integers(int(sl_lo), int(sl_hi) + 1))

    if split == "ood_workload":
        # Outside training workload mix (§16.1)
        job_mix["large_qubit_prob"] = 0.25
        job_mix["slack_median_ticks"] = max(6.0, float(job_mix.get("slack_median_ticks", 20.0)) * 0.65)
        params["tight_deadline_frac"] = 0.45

    config_id = f"{split}_{family}_{idx:03d}"
    scen_cfg = ScenarioConfig(
        family=family,
        params=params,
        job_mix=job_mix,
        horizon_ticks=horizon,
        config_id=config_id,
    )
    cfg_hash = sha256_json(
        {
            "family": scen_cfg.family,
            "params": scen_cfg.params,
            "job_mix": scen_cfg.job_mix,
            "horizon_ticks": scen_cfg.horizon_ticks,
            "split_seed_tag": cfg_seed,
        }
    )
    return SplitConfigRecord(
        split=split,
        family=family,
        config_id=config_id,
        seed=cfg_seed,
        config=scen_cfg,
        config_hash=cfg_hash,
    )


def generate_split_configs(
    profile: str = "smoke",
    *,
    base_seed: int = 0,
    final_unlocked: bool = False,
    splits: tuple[SplitName, ...] | None = None,
    repo_root: Path | None = None,
) -> dict[SplitName, list[SplitConfigRecord]]:
    """Draw scenario configurations per split from configs/splits.yaml and configs/profiles/{profile}.yaml.

    Refuses access to test/OOD splits unless final_unlocked=True (--final) (§16.1).
    """
    root = repo_root or _default_repo_root()
    requested = splits if splits is not None else ("train", "val")
    for sp in requested:
        if sp in LOCKED_SPLITS and not final_unlocked:
            raise PermissionError(
                f"Split {sp!r} is locked and cannot be accessed without final_unlocked=True (--final)."
            )

    prof_raw = yaml.safe_load((root / "configs" / "profiles" / f"{profile}.yaml").read_text(encoding="utf-8"))
    splits_raw = yaml.safe_load((root / "configs" / "splits.yaml").read_text(encoding="utf-8"))["splits"]
    counts = prof_raw["configs_per_family"]

    base_scenarios: dict[str, dict[str, Any]] = {}
    for fam in SCENARIO_FAMILIES:
        base_scenarios[fam] = yaml.safe_load(
            (root / "configs" / "scenarios" / f"{fam}.yaml").read_text(encoding="utf-8")
        )

    out: dict[SplitName, list[SplitConfigRecord]] = {}
    for sp in requested:
        n_per_fam = int(counts[sp])
        sp_spec = splits_raw[sp]
        records: list[SplitConfigRecord] = []
        for fam in SCENARIO_FAMILIES:
            for idx in range(n_per_fam):
                records.append(_draw_single_config(sp, fam, idx, base_scenarios[fam], sp_spec, base_seed))
        out[sp] = records
    return out


def draw_trace_seeds(
    split_records: dict[SplitName, list[SplitConfigRecord]],
    eval_seeds_per_config: int = 1,
    base_seed: int = 0,
) -> dict[SplitName, list[int]]:
    """Derive globally disjoint per-(split, config, eval_seed) trace RNG seeds (§16.1)."""
    out: dict[SplitName, list[int]] = {}
    for sp, recs in split_records.items():
        seeds: list[int] = []
        for rec in recs:
            for s_idx in range(eval_seeds_per_config):
                seeds.append(derive_seed(base_seed, sp, rec.family, rec.config_id, s_idx, "trace"))
        out[sp] = seeds
    return out


def verify_split_disjointness(
    split_records: dict[SplitName, list[SplitConfigRecord]],
    trace_seeds: dict[SplitName, list[int]] | None = None,
) -> None:
    """Verify config hashes, config IDs, and trace seeds are pairwise disjoint across splits (§16.1, Gate 2)."""
    seen_hashes: dict[str, SplitName] = {}
    seen_ids: dict[str, SplitName] = {}
    for sp, recs in split_records.items():
        for rec in recs:
            if rec.config_hash in seen_hashes:
                raise ContractError(
                    f"Config hash collision/leakage between {seen_hashes[rec.config_hash]!r} and {sp!r}: {rec.config_hash}"
                )
            seen_hashes[rec.config_hash] = sp
            if rec.config_id in seen_ids:
                raise ContractError(
                    f"Config ID collision between {seen_ids[rec.config_id]!r} and {sp!r}: {rec.config_id}"
                )
            seen_ids[rec.config_id] = sp

    if trace_seeds is not None:
        seen_seeds: dict[int, SplitName] = {}
        for sp, seeds in trace_seeds.items():
            for s in seeds:
                if s in seen_seeds:
                    raise ContractError(
                        f"Trace seed collision/leakage between {seen_seeds[s]!r} and {sp!r}: {s}"
                    )
                seen_seeds[s] = sp
