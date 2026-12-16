"""Non-dominated Pareto filtering and exact d<=5 hypervolume (minimisation convention) (§11.3, §14.12)."""

from __future__ import annotations

from typing import Any

import numpy as np

from qrapid.core.errors import ContractError


def _validate_objective_matrix(F: Any, *, name: str = "F") -> np.ndarray:
    arr = np.asarray(F)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ContractError(f"{name} must be 2D with shape (m, d>=1), got shape {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ContractError(f"{name} must have real numeric dtype, got {arr.dtype!r}")
    out = arr.astype(np.float64)
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ContractError(f"{name} contains non-finite values (NaN/Inf)")
    return out


def pareto_front(F: np.ndarray) -> np.ndarray:
    """Return unique non-dominated rows of F under componentwise minimisation (§11.3, §14.12)."""
    mat = _validate_objective_matrix(F, name="F")
    if mat.shape[0] == 0:
        return np.zeros((0, mat.shape[1]), dtype=np.float64)

    uniq = np.unique(mat, axis=0)
    n = uniq.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if np.all(uniq[j] <= uniq[i]) and np.any(uniq[j] < uniq[i]):
                keep[i] = False
                break
    return uniq[keep].copy()


def _hv_recursive(front: np.ndarray, ref: np.ndarray) -> float:
    """Exact recursive dimension-sweep hypervolume for sorted non-dominated minimisation front."""
    m, d = front.shape
    if m == 0:
        return 0.0
    if d == 1:
        return float(ref[0] - np.min(front[:, 0]))
    if d == 2:
        order = np.argsort(front[:, 0], kind="mergesort")
        pts = front[order]
        total = 0.0
        for i in range(m):
            x_next = float(pts[i + 1, 0]) if i + 1 < m else float(ref[0])
            width = x_next - float(pts[i, 0])
            height = float(ref[1]) - float(pts[i, 1])
            if width > 0.0 and height > 0.0:
                total += width * height
        return float(total)

    order = np.argsort(front[:, d - 1], kind="mergesort")
    pts = front[order]
    total_vol = 0.0
    ref_sub = ref[: d - 1]

    i = 0
    while i < m:
        z_cur = float(pts[i, d - 1])
        # Group duplicate points sharing identical z_cur coordinate before slicing to next distinct z
        j = i + 1
        while j < m and float(pts[j, d - 1]) == z_cur:
            j += 1
        z_next = float(pts[j, d - 1]) if j < m else float(ref[d - 1])
        dz = z_next - z_cur
        if dz > 0.0:
            sub_front = pareto_front(pts[:j, : d - 1])
            total_vol += dz * _hv_recursive(sub_front, ref_sub)
        i = j

    return float(total_vol)


def hypervolume(F: np.ndarray, ref: np.ndarray) -> float:
    """Exact dominated hypervolume for d <= 5 under componentwise minimisation wrt ref (§14.12)."""
    mat = _validate_objective_matrix(F, name="F")
    d = mat.shape[1]
    if d > 5:
        raise ContractError(f"Exact hypervolume supports d <= 5 objectives, got d={d}")

    ref_arr = np.asarray(ref)
    if ref_arr.ndim != 1 or ref_arr.shape != (d,):
        raise ContractError(f"ref must have shape ({d},), got {ref_arr.shape}")
    if ref_arr.dtype == np.bool_ or not (
        np.issubdtype(ref_arr.dtype, np.integer) or np.issubdtype(ref_arr.dtype, np.floating)
    ):
        raise ContractError(f"ref must have real numeric dtype, got {ref_arr.dtype!r}")
    ref_f = ref_arr.astype(np.float64)
    if not np.all(np.isfinite(ref_f)):
        raise ContractError("ref contains non-finite values (NaN/Inf)")

    if mat.shape[0] == 0:
        return 0.0

    # Keep strictly dominated points within the reference box
    strict_mask = np.all(mat < ref_f[None, :], axis=1)
    if not np.any(strict_mask):
        return 0.0
    front = pareto_front(mat[strict_mask])
    return _hv_recursive(front, ref_f)
