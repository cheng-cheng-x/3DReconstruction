"""2D graph geometry for elc_iso_radius_grow (copied from BRCA_V2 elc_iso_radius_grow/data.py)."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def angles_2d(m: int) -> np.ndarray:
    m = int(max(8, m))
    return np.linspace(0.0, 2.0 * math.pi, num=m, endpoint=False, dtype=np.float32)


def mask_centers(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = mask.reshape(-1).astype(np.int64, copy=False)
    nz_idx = np.flatnonzero(labels > 0)
    if nz_idx.size == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    nz_labels = labels[nz_idx]
    max_label = int(nz_labels.max())
    counts = np.bincount(nz_labels, minlength=max_label + 1)
    valid = np.nonzero(counts[1:] > 0)[0] + 1
    w = mask.shape[1]
    ys = (nz_idx // w).astype(np.float64)
    xs = (nz_idx % w).astype(np.float64)
    sum_x = np.bincount(nz_labels, weights=xs, minlength=max_label + 1)
    sum_y = np.bincount(nz_labels, weights=ys, minlength=max_label + 1)
    cx = (sum_x[valid] / counts[valid]).astype(np.float32)
    cy = (sum_y[valid] / counts[valid]).astype(np.float32)
    return valid.astype(np.int64), cx, cy


def ray_lengths_for_label(
    mask: np.ndarray, label_id: int, cx: float, cy: float, ang: np.ndarray
) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((ang.shape[0],), dtype=np.float32)
    max_r = float(math.hypot(h, w))
    step = 0.5
    for i, th in enumerate(ang.tolist()):
        ct = math.cos(float(th))
        st = math.sin(float(th))
        r = 0.0
        last_in = 0.0
        while r <= max_r:
            x = cx + r * ct
            y = cy + r * st
            xi = int(round(x))
            yi = int(round(y))
            if xi < 0 or xi >= w or yi < 0 or yi >= h:
                break
            if int(mask[yi, xi]) == int(label_id):
                last_in = r
                r += step
                continue
            break
        out[i] = float(last_in)
    return out


def build_knn_edges(xy: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    n = int(xy.shape[0])
    if n <= 1:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    k_eff = int(max(1, min(k, n - 1)))
    d = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(d, np.inf)
    nn_idx = np.argpartition(d, kth=np.arange(k_eff), axis=1)[:, :k_eff]
    src = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    dst = nn_idx.reshape(-1).astype(np.int64, copy=False)
    return src, dst
