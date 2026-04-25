"""Per-tile computation of nucleus/cell volumes and N:C ratio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _softplus(x: np.ndarray) -> np.ndarray:
    # Stable softplus for float32/float64 numpy arrays.
    x = np.asarray(x)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def _a2d_from_rho(rho2d: np.ndarray) -> np.ndarray:
    # Discrete approximation of A_2d = 0.5 * integral rho(theta)^2 dtheta.
    m = int(rho2d.shape[1]) if rho2d.ndim == 2 else 0
    m = max(m, 1)
    dtheta = (2.0 * math.pi) / float(m)
    return 0.5 * dtheta * np.sum(rho2d * rho2d, axis=1)


def _ellipsoid_axes_from_diag_off(
    diag_raw: np.ndarray, off: np.ndarray, *, diag_eps: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (axes, evals) where axes are semi-axis lengths sorted descending.

    Q = L L^T + eps I, where L lower-tri constructed from (softplus(diag_raw)+eps, off).
    evals: eigenvalues of Q (ascending); axes = 1/sqrt(evals).
    """
    diag_raw = np.asarray(diag_raw, dtype=np.float64)
    off = np.asarray(off, dtype=np.float64)
    n = int(diag_raw.shape[0])
    d = _softplus(diag_raw) + float(diag_eps)
    L = np.zeros((n, 3, 3), dtype=np.float64)
    L[:, 0, 0] = d[:, 0]
    L[:, 1, 1] = d[:, 1]
    L[:, 2, 2] = d[:, 2]
    L[:, 1, 0] = off[:, 0]
    L[:, 2, 0] = off[:, 1]
    L[:, 2, 1] = off[:, 2]
    Q = L @ np.transpose(L, (0, 2, 1))
    Q[:, 0, 0] += float(diag_eps)
    Q[:, 1, 1] += float(diag_eps)
    Q[:, 2, 2] += float(diag_eps)
    evals = np.linalg.eigvalsh(Q)
    evals = np.clip(evals, 1e-9, np.inf)
    axes = evals ** (-0.5)
    # axes currently correspond to evals ascending; we want r1>=r2>=r3
    axes = np.sort(axes, axis=1)[:, ::-1]
    return axes.astype(np.float32), evals.astype(np.float32)


def _vol_cell_from_axes(axes: np.ndarray) -> np.ndarray:
    axes = np.asarray(axes, dtype=np.float64)
    return ((4.0 / 3.0) * math.pi * axes[:, 0] * axes[:, 1] * axes[:, 2]).astype(np.float32)


def _vol_nuc_from_rho(rho2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rho2d = np.asarray(rho2d, dtype=np.float64)
    a2d = _a2d_from_rho(rho2d).astype(np.float32)
    mean_rho = np.mean(rho2d, axis=1).astype(np.float32)
    v_nuc = ((4.0 / 3.0) * mean_rho * a2d).astype(np.float32)
    return v_nuc, a2d, mean_rho


@dataclass
class TileResult:
    ok: bool
    patch_id: str
    n_nodes: int = 0
    table: Optional["pyarrow.Table"] = None
    error: str = ""


def compute_tile_table(
    *,
    patch_id: str,
    split: str,
    class_dir: str,
    sample_path: Path,
    pred_path: Path,
    diag_eps: float,
    ncr_definition: str,
    drop_degenerate: bool,
    min_nodes: int,
) -> TileResult:
    """Compute per-nucleus metrics for one tile and return an Arrow table."""
    try:
        import pyarrow as pa
    except Exception as e:  # pragma: no cover
        return TileResult(ok=False, patch_id=str(patch_id), error=f"pyarrow import failed: {e}")

    try:
        if not sample_path.is_file():
            return TileResult(ok=False, patch_id=str(patch_id), error=f"missing sample_path: {sample_path}")
        if not pred_path.is_file():
            return TileResult(ok=False, patch_id=str(patch_id), error=f"missing pred_path: {pred_path}")

        z = np.load(sample_path, allow_pickle=False)
        p = np.load(pred_path, allow_pickle=False)

        rho2d = z["rho2d"].astype(np.float32)
        n_nodes = int(rho2d.shape[0])
        if n_nodes < int(min_nodes):
            return TileResult(ok=True, patch_id=str(patch_id), n_nodes=n_nodes, table=pa.table({}))

        # Labels / meta (stored as 0-d arrays)
        label_7 = str(z.get("label_7", ""))
        label_3 = str(z.get("label_3", ""))
        class_idx = int(z.get("class_idx", -1))

        diag_raw = p["diag_raw"].astype(np.float32)
        off = p["off"].astype(np.float32)
        if int(diag_raw.shape[0]) != n_nodes or int(off.shape[0]) != n_nodes:
            return TileResult(
                ok=False,
                patch_id=str(patch_id),
                error=f"n_nodes mismatch sample={n_nodes} pred={diag_raw.shape[0]}",
            )

        v_nuc, a2d, mean_rho = _vol_nuc_from_rho(rho2d)
        axes, _evals = _ellipsoid_axes_from_diag_off(diag_raw, off, diag_eps=float(diag_eps))
        v_cell = _vol_cell_from_axes(axes)
        eta = (v_nuc / np.clip(v_cell, 1e-9, np.inf)).astype(np.float32)

        v_cyto = (v_cell - v_nuc).astype(np.float32)
        degenerate = v_cyto <= 1e-6

        if str(ncr_definition).strip().lower() in {"strict", "nc", "n:c", "ncr"}:
            nc_ratio = np.where(~degenerate, v_nuc / np.clip(v_cyto, 1e-9, np.inf), np.nan).astype(np.float32)
        elif str(ncr_definition).strip().lower() in {"eta", "vnuc_over_vcell"}:
            nc_ratio = eta.astype(np.float32)
        else:
            return TileResult(ok=False, patch_id=str(patch_id), error=f"unknown ncr_definition: {ncr_definition}")

        if bool(drop_degenerate):
            keep = ~degenerate
        else:
            keep = np.ones((n_nodes,), dtype=bool)

        node_idx = np.arange(n_nodes, dtype=np.int32)
        node_idx = node_idx[keep]

        tbl = pa.table(
            {
                "patch_id": np.array([str(patch_id)] * int(node_idx.shape[0])),
                "node_idx": node_idx,
                "split": np.array([str(split)] * int(node_idx.shape[0])),
                "class_dir": np.array([str(class_dir)] * int(node_idx.shape[0])),
                "class_idx": np.full((int(node_idx.shape[0]),), int(class_idx), dtype=np.int32),
                "label_7": np.array([label_7] * int(node_idx.shape[0])),
                "label_3": np.array([label_3] * int(node_idx.shape[0])),
                "V_nuc": v_nuc[keep],
                "V_cell": v_cell[keep],
                "V_cyto": v_cyto[keep],
                "eta": eta[keep],
                "nc_ratio": nc_ratio[keep],
                "degenerate": degenerate[keep].astype(bool),
                "a2d_analytic": a2d[keep],
                "mean_rho": mean_rho[keep],
                "r1": axes[keep, 0],
                "r2": axes[keep, 1],
                "r3": axes[keep, 2],
            }
        )
        return TileResult(ok=True, patch_id=str(patch_id), n_nodes=n_nodes, table=tbl)
    except Exception as e:
        return TileResult(ok=False, patch_id=str(patch_id), error=str(e))

