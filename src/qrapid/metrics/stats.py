"""Statistical inference, calibration metrics, and multiple-comparison utilities (§14.12, §17.3)."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from scipy import stats as scipy_stats

from qrapid.core.errors import ContractError
from qrapid.core.seeding import make_rng


def _validate_int_param(
    value: Any,
    *,
    name: str,
    min_value: int | None = None,
    max_value: int | None = (1 << 64) - 1,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ContractError(f"{name} must be an integer, got {value!r}")
    val = int(value)
    if min_value is not None and val < min_value:
        raise ContractError(f"{name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ContractError(f"{name} overflows bound {max_value}, got {val}")
    return val


def _validate_1d_finite(values: Any, *, name: str, min_len: int = 1) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ContractError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size < min_len:
        raise ContractError(f"{name} length {arr.size} < required {min_len}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ContractError(f"{name} must be a real numeric array, got dtype={arr.dtype!r}")
    out = arr.astype(np.float64)
    if not np.all(np.isfinite(out)):
        raise ContractError(f"{name} contains non-finite values (NaN/Inf)")
    return out


def _validate_paired(a: Any, b: Any, *, min_len: int = 1) -> tuple[np.ndarray, np.ndarray]:
    arr_a = _validate_1d_finite(a, name="a", min_len=min_len)
    arr_b = _validate_1d_finite(b, name="b", min_len=min_len)
    if arr_a.shape != arr_b.shape:
        raise ContractError(f"Paired arrays must have equal length, got {arr_a.shape} != {arr_b.shape}")
    return arr_a, arr_b


def bootstrap_ci(
    x: Any,
    stat: Callable[..., Any] = np.mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int | np.random.SeedSequence = 0,
) -> tuple[float, float, float]:
    """Compute (point_estimate, ci_low, ci_high) via seeded percentile bootstrap (§14.12)."""
    arr = _validate_1d_finite(x, name="x", min_len=1)
    n_boot_i = _validate_int_param(n_boot, name="n_boot", min_value=1)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ContractError(f"alpha must be float in (0, 1), got {alpha!r}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ContractError(f"alpha must satisfy 0 < alpha < 1, got {alpha!r}")
    if not callable(stat):
        raise ContractError("stat must be callable")
    if isinstance(seed, np.random.SeedSequence):
        seed_norm: int | np.random.SeedSequence = seed
    else:
        seed_norm = _validate_int_param(seed, name="seed", min_value=0)

    point = float(stat(arr))
    if not math.isfinite(point):
        raise ContractError(f"Point statistic is non-finite: {point!r}")

    rng = make_rng(seed_norm)
    n = arr.shape[0]
    boot_stats = np.empty(n_boot_i, dtype=np.float64)

    # Probe whether stat supports vectorized axis=1 calls
    use_axis = False
    probe = arr[rng.integers(0, n, size=(2, n))]
    try:
        res_probe = np.asarray(stat(probe, axis=1), dtype=np.float64)
        if res_probe.shape == (2,) and np.all(np.isfinite(res_probe)):
            use_axis = True
    except TypeError:
        use_axis = False

    # Re-create RNG cleanly so probe never shifts the bootstrap stream
    rng = make_rng(seed_norm)
    chunk = 1000
    pos = 0
    while pos < n_boot_i:
        k = min(chunk, n_boot_i - pos)
        idx = rng.integers(0, n, size=(k, n))
        samples = arr[idx]
        if use_axis:
            vals = np.asarray(stat(samples, axis=1), dtype=np.float64)
        else:
            vals = np.array([float(stat(samples[r])) for r in range(k)], dtype=np.float64)
        boot_stats[pos : pos + k] = vals
        pos += k

    lo, hi = np.quantile(boot_stats, [alpha_f / 2.0, 1.0 - alpha_f / 2.0])
    return point, float(lo), float(hi)


def paired_wilcoxon(a: Any, b: Any) -> tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test (returns (0.0, 1.0) on all-zero diffs per ADR-0003)."""
    arr_a, arr_b = _validate_paired(a, b, min_len=1)
    diff = arr_a - arr_b
    if np.all(diff == 0.0):
        return 0.0, 1.0
    res = scipy_stats.wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def cliffs_delta_paired(a: Any, b: Any) -> float:
    """Matched-pair Cliff dominance delta mean(sign(a - b)) in [-1, 1] (§14.12, ADR-0003)."""
    arr_a, arr_b = _validate_paired(a, b, min_len=1)
    return float(np.mean(np.sign(arr_a - arr_b)))


def hodges_lehmann_shift(a: Any, b: Any) -> float:
    """Paired Hodges-Lehmann pseudomedian of d = a - b over all Walsh averages (d_i + d_j)/2 (§14.12)."""
    arr_a, arr_b = _validate_paired(a, b, min_len=1)
    d = arr_a - arr_b
    iu0, iu1 = np.triu_indices(d.shape[0])
    walsh = 0.5 * (d[iu0] + d[iu1])
    return float(np.median(walsh))


def cohens_dz(a: Any, b: Any) -> float:
    """Paired-sample Cohen's d_z = mean(a - b) / std(a - b, ddof=1) (§14.12).

    Degenerate zero-variance convention (F-4):
      - If std(a - b, ddof=1) == 0 and mean(a - b) == 0 (identical paired vectors),
        returns 0.0 (zero standardised shift).
      - If std(a - b, ddof=1) == 0 and mean(a - b) != 0 (constant non-zero shift with
        zero within-pair variance), returns ±inf matching the sign of mean(a - b).
        Callers formatting JSON/tables must guard `math.isinf` before serialisation.
    """
    arr_a, arr_b = _validate_paired(a, b, min_len=2)
    d = arr_a - arr_b
    sd = float(np.std(d, ddof=1))
    mu = float(np.mean(d))
    if sd == 0.0:
        return 0.0 if mu == 0.0 else float(math.copysign(math.inf, mu))
    return float(mu / sd)


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, tuple[float, bool]]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment returning {name: (p_adj, reject)} (§14.12)."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ContractError(f"alpha must be float in (0, 1), got {alpha!r}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ContractError(f"alpha must satisfy 0 < alpha < 1, got {alpha!r}")
    if not isinstance(pvals, dict):
        raise ContractError(f"pvals must be dict[str, float], got {type(pvals)!r}")
    if not pvals:
        return {}

    cleaned: list[tuple[float, str]] = []
    for k, v in pvals.items():
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ContractError(f"Invalid p-value for {k!r}: {v!r}")
        pv = float(v)
        if not math.isfinite(pv) or not (0.0 <= pv <= 1.0):
            raise ContractError(f"p-value for {k!r} must be in [0, 1], got {pv!r}")
        cleaned.append((pv, str(k)))

    cleaned.sort(key=lambda item: (item[0], item[1]))
    m = len(cleaned)
    out: dict[str, tuple[float, bool]] = {}
    prev_adj = 0.0
    for rank, (pv, name) in enumerate(cleaned):
        adj = min(1.0, max(prev_adj, float(m - rank) * pv))
        prev_adj = adj
        out[name] = (float(adj), bool(adj <= alpha_f))

    return {str(k): out[str(k)] for k in pvals}


def jain_fairness(x: Any) -> float:
    """Jain's fairness index (sum x)^2 / (n * sum x^2) for non-negative values (§14.12)."""
    arr = _validate_1d_finite(x, name="x", min_len=1)
    if np.any(arr < 0.0):
        raise ContractError("jain_fairness requires non-negative values")
    denom = float(arr.shape[0]) * float(np.sum(arr ** 2))
    if denom == 0.0:
        return 1.0
    num = float(np.sum(arr) ** 2)
    return float(num / denom)


def brier(p: Any, y: Any) -> float:
    """Brier score mean((p - y)^2) for predicted probabilities p in [0,1] and binary outcomes y in {0,1}."""
    arr_p, arr_y = _validate_paired(p, y, min_len=1)
    if np.any((arr_p < 0.0) | (arr_p > 1.0)):
        raise ContractError("Predicted probabilities p must lie in [0, 1]")
    if not np.all((arr_y == 0.0) | (arr_y == 1.0)):
        raise ContractError("Outcomes y must be binary (0 or 1)")
    return float(np.mean((arr_p - arr_y) ** 2))


def reliability_curve(p: Any, y: Any, bins: int = 10) -> dict[str, Any]:
    """Compute binned calibration reliability curve and Expected Calibration Error (ECE) (§14.12, §16.8)."""
    arr_p, arr_y = _validate_paired(p, y, min_len=1)
    if np.any((arr_p < 0.0) | (arr_p > 1.0)):
        raise ContractError("Predicted probabilities p must lie in [0, 1]")
    if not np.all((arr_y == 0.0) | (arr_y == 1.0)):
        raise ContractError("Outcomes y must be binary (0 or 1)")
    bins_i = _validate_int_param(bins, name="bins", min_value=1)

    edges = np.linspace(0.0, 1.0, bins_i + 1, dtype=np.float64)
    bin_ids = np.minimum(bins_i - 1, np.floor(arr_p * float(bins_i)).astype(np.int64))
    counts = np.zeros(bins_i, dtype=np.int64)
    prob_pred = np.full(bins_i, np.nan, dtype=np.float64)
    prob_true = np.full(bins_i, np.nan, dtype=np.float64)

    n = arr_p.shape[0]
    ece = 0.0
    for b in range(bins_i):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        counts[b] = cnt
        if cnt > 0:
            mp = float(np.mean(arr_p[mask]))
            mt = float(np.mean(arr_y[mask]))
            prob_pred[b] = mp
            prob_true[b] = mt
            ece += (float(cnt) / float(n)) * abs(mt - mp)

    return {
        "bin_edges": edges,
        "prob_pred": prob_pred,
        "prob_true": prob_true,
        "counts": counts,
        "ece": float(ece),
        "brier": float(np.mean((arr_p - arr_y) ** 2)),
    }
