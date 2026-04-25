"""Build RoI-level feature tables from per-nucleus N:C table + graph/pred npz."""

from __future__ import annotations

import os

# Avoid over-subscription when featurize runs many ProcessPool workers: each
# worker can still trigger threaded BLAS for small eigh on (N,3,3) batches.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.random_projection import GaussianRandomProjection

from .io_utils import Dirs, load_config, map_project_path, resolve_pred_index_parquet, setup_logging

LOGGER_NAME = "bracs.downstream_roi_cls_v1"

# v2: F2D = pure 2D (no 3D scales). F3D = 3D predicate + ellipsoid-surface neighbor gap.
F2D_SCALARS = [
    "mask_area",  # nucleus area in pixels
    "rho_cv",  # std(rho)/mean(rho)
    "knn_dist_mean_rel",  # mean planar 2D edge distance / sqrt(area) (scale-normalized)
]

F3D_SCALARS = [
    "V_cell",
    "nc_ratio",
    "ecc_rel_3d",  # ||(dx,dy,dz_nuc2cell)|| / r_eq
    "knn_cell_gap_rel",  # mean along-edge ellipsoid surface gap / r_eq (at source)
    "knn_dist_mean_3d",
    "knn_dist_mean_3d_rel",
]

STAT_NAMES = ["mean", "std", "cv", "p05", "p25", "p50", "p75", "p95"]

_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)

F3D_GROUPS: Dict[str, List[str]] = {
    "vol": ["V_cell", "nc_ratio"],
    "ecc": ["ecc_rel_3d"],
    "pack": ["knn_cell_gap_rel", "knn_dist_mean_3d_rel"],
}

# Must match train.py META_COLS: columns excluded from model feature matrix.
_META_NOT_FEATURES = {"roi_key", "roi_id", "split", "class_dir", "label_7", "label_3", "n_nuclei"}


def _build_f2d_dummy_df(df2: pd.DataFrame, df3: pd.DataFrame, *, rp_seed: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """F2D ⊕ F_dummy with dim(F_dummy) == dim(F3D); label-free random map from F2D only."""
    f2_cols = [c for c in df2.columns if c not in _META_NOT_FEATURES]
    f3_cols = [c for c in df3.columns if c not in _META_NOT_FEATURES]
    d2, d3 = len(f2_cols), len(f3_cols)
    if d2 < 1 or d3 < 1:
        raise ValueError(f"f2d_dummy: empty feature cols d2={d2} d3={d3}")

    df2s = df2.sort_values("roi_key", kind="mergesort").reset_index(drop=True)
    df3s = df3.sort_values("roi_key", kind="mergesort").reset_index(drop=True)
    if not (df2s["roi_key"].astype(str).values == df3s["roi_key"].astype(str).values).all():
        raise ValueError("f2d_dummy: roi_key alignment failed after sort (f2d vs f3d row mismatch)")

    X = df2s[f2_cols].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(int(rp_seed))
    sigma = 1.0 / np.sqrt(float(d2))
    if d2 >= d3:
        W = rng.normal(loc=0.0, scale=sigma, size=(d2, d3)).astype(np.float64)
        Z = X @ W
        method = "random_linear_dense"
    else:
        grp = GaussianRandomProjection(
            n_components=int(d3),
            random_state=int(rp_seed),
        )
        Z = grp.fit_transform(X).astype(np.float64)
        method = "gaussian_random_projection_sklearn"

    rp_names = [f"rp_{j:04d}" for j in range(d3)]
    zpart = pd.DataFrame({"roi_key": df2s["roi_key"].astype(str).values})
    for j, name in enumerate(rp_names):
        zpart[name] = Z[:, j].astype(np.float64)
    # Left-join onto original df2 row order (must match roi_features_f2d.parquet for paired eval).
    out = df2.merge(zpart, on="roi_key", how="left", validate="one_to_one")
    miss = int(out[rp_names[0]].isna().sum()) if rp_names else 0
    if miss:
        raise ValueError(f"f2d_dummy: merge left join produced {miss} missing rows")

    meta: Dict[str, Any] = {
        "method": method,
        "rp_seed": int(rp_seed),
        "d2": int(d2),
        "d3": int(d3),
        "f2d_feature_cols": list(f2_cols),
        "sigma": float(sigma),
    }
    return out, meta


def roi_key_from_patch_id(patch_id: str) -> str:
    parts = str(patch_id).split("/")
    if len(parts) >= 4:
        return "/".join(parts[:3])
    raise ValueError(f"bad patch_id (expected split/class_dir/roi_id/tile): {patch_id!r}")


def _edge_per_node_mean(n_nodes: int, src: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mean of edge weights w per source node (O(E); all w finite)."""
    src = np.asarray(src, dtype=np.int64).reshape(-1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    n_nodes = int(n_nodes)
    cnt = np.bincount(src, minlength=n_nodes).astype(np.float64)
    tot = np.bincount(src, weights=w, minlength=n_nodes)
    out = np.full(n_nodes, np.nan, dtype=np.float64)
    m = cnt > 0.0
    out[m] = tot[m] / cnt[m]
    return out


def _edge_per_node_mean_finite(n_nodes: int, src: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mean w per source node, ignoring non-finite w (O(E))."""
    src = np.asarray(src, dtype=np.int64).reshape(-1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    n_nodes = int(n_nodes)
    m = np.isfinite(w) & (src >= 0) & (src < n_nodes)
    sum_w = np.bincount(src[m], weights=w[m], minlength=n_nodes)
    cnt = np.bincount(src[m], minlength=n_nodes)
    out = np.full(n_nodes, np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = sum_w[ok] / cnt[ok]
    return out


def _softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def _ellipsoid_Q_v1(
    diag_raw: np.ndarray, off: np.ndarray, diag_eps: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Q = L L^T + eps I; v1 = unit eigenvector for smallest eval (largest semi-axis)."""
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
    _ev, evecs = np.linalg.eigh(Q)
    v1 = evecs[:, :, 0].astype(np.float64)
    norm = np.linalg.norm(v1, axis=1, keepdims=True)
    v1 = v1 / np.clip(norm, 1e-9, None)
    return Q, v1


def _patch_nucleus_frame(
    patch_id: str,
    sample_path: Path,
    pred_path: Path,
    ncr_tile: pd.DataFrame,
    directions_2d: int,
    diag_eps: float,
) -> pd.DataFrame:
    """One row per nucleus in ncr_tile (same filtering as N:C pipeline)."""
    z = np.load(sample_path, allow_pickle=False)
    p = np.load(pred_path, allow_pickle=False)
    rho2d = z["rho2d"].astype(np.float32)
    n_all = int(rho2d.shape[0])
    m = int(rho2d.shape[1])
    if m != int(directions_2d):
        raise ValueError(f"rho2d M={m} != directions_2d={directions_2d} patch={patch_id}")

    edge_src = z["edge_src"].astype(np.int64, copy=False)
    edge_dst = z["edge_dst"].astype(np.int64, copy=False)
    edge_feat = z["edge_feat"].astype(np.float32, copy=False)
    mask_area = z["mask_area"].astype(np.float32, copy=False)
    dist2d = edge_feat[:, 2].astype(np.float64, copy=False)
    km = _edge_per_node_mean(n_all, edge_src, dist2d)

    if "xy" not in z:
        raise ValueError(f"sample missing xy key patch={patch_id}")
    xy = z["xy"].astype(np.float64, copy=False)
    if xy.ndim != 2 or int(xy.shape[1]) < 2:
        raise ValueError(f"xy shape {getattr(xy, 'shape', None)} patch={patch_id}")

    mean_rho = np.mean(rho2d, axis=1).astype(np.float64)
    std_rho = np.std(rho2d, axis=1).astype(np.float64)
    rho_cv_node = std_rho / np.clip(mean_rho, 1e-9, None)

    z_nuc = p["z_nuc_raw"].astype(np.float64).reshape(-1)
    z_cell = p["z_cell_raw"].astype(np.float64).reshape(-1)
    dxdy = p["dxdy"].astype(np.float64)
    if dxdy.ndim != 2 or dxdy.shape[1] != 2:
        raise ValueError(f"dxdy shape {dxdy.shape} patch={patch_id}")

    diag_raw = p["diag_raw"].astype(np.float64)
    off = p["off"].astype(np.float64)
    if int(diag_raw.shape[0]) != n_all or int(off.shape[0]) != n_all:
        raise ValueError(f"pred shape mismatch patch={patch_id}")
    Q, _v1 = _ellipsoid_Q_v1(diag_raw, off, diag_eps=float(diag_eps))

    # 3D cell center (nucleus xy + in-plane head offset, z = cell)
    c = np.stack(
        [xy[:, 0] + dxdy[:, 0], xy[:, 1] + dxdy[:, 1], z_cell],
        axis=1,
    )

    # 3D KNN mean center distance per node (rebuild KNN in 3D)
    # Infer K from existing 2D graph out-degree (typically constant).
    deg = np.bincount(edge_src, minlength=n_all).astype(np.int64, copy=False)
    k_infer = int(np.median(deg[deg > 0])) if np.any(deg > 0) else 0
    k = max(1, k_infer)
    kq = min(int(k) + 1, n_all)  # include self; drop it later
    if kq <= 1:
        knn3d_mean = np.full(n_all, np.nan, dtype=np.float64)
    else:
        nn = NearestNeighbors(n_neighbors=kq, algorithm="auto", metric="euclidean")
        nn.fit(c)
        dists, _idx = nn.kneighbors(c, return_distance=True)
        # dists[:,0] is self-distance 0; mean over remaining neighbors
        knn3d_mean = np.mean(dists[:, 1:], axis=1).astype(np.float64)

    # Ellipsoid surface gap along line-of-centers (vectorized)
    delta = c[edge_dst] - c[edge_src]
    dist3 = np.linalg.norm(delta, axis=1)
    u = np.zeros_like(delta)
    okd = dist3 > 1e-12
    u[okd] = delta[okd] / dist3[okd, None]
    uQu_s = np.einsum("ei,eij,ej->e", u, Q[edge_src], u)
    uQu_d = np.einsum("ei,eij,ej->e", u, Q[edge_dst], u)
    rho_s = 1.0 / np.sqrt(np.clip(uQu_s, 1e-12, None))
    rho_d = 1.0 / np.sqrt(np.clip(uQu_d, 1e-12, None))
    gap = dist3 - rho_s - rho_d

    nodes = ncr_tile["node_idx"].astype(np.int64).values
    if np.any(nodes < 0) or np.any(nodes >= n_all):
        raise ValueError(f"node_idx out of range patch={patch_id}")

    r1 = ncr_tile["r1"].astype(np.float64).values
    r2 = ncr_tile["r2"].astype(np.float64).values
    r3 = ncr_tile["r3"].astype(np.float64).values
    r_eq_node = (r1 * r2 * r3) ** (1.0 / 3.0)
    r1_r2 = r1 / np.clip(r2, 1e-9, None)
    r1_r3 = r1 / np.clip(r3, 1e-9, None)

    r_eq_full = np.full(n_all, np.nan, dtype=np.float64)
    r_eq_full[nodes] = r_eq_node
    r_eq_s = r_eq_full[edge_src]
    gap_rel = np.where(
        np.isfinite(r_eq_s) & (r_eq_s > 1e-12), gap / r_eq_s, np.nan
    )
    knn_gap_full = _edge_per_node_mean_finite(n_all, edge_src, gap_rel)

    ecc_3d = np.sqrt(dxdy[:, 0] ** 2 + dxdy[:, 1] ** 2 + (z_cell - z_nuc) ** 2)
    ecc_rel_3d_out = (ecc_3d[nodes] / np.clip(r_eq_node, 1e-9, None)).astype(
        np.float64
    )

    km_rel_out = (km[nodes] / np.clip(np.sqrt(mask_area[nodes].astype(np.float64)), 1e-9, None)).astype(
        np.float64
    )
    knn3d_mean_out = knn3d_mean[nodes].astype(np.float64)
    knn3d_mean_rel_out = (knn3d_mean_out / np.clip(r_eq_node, 1e-9, None)).astype(np.float64)

    out = pd.DataFrame(
        {
            "patch_id": patch_id,
            "node_idx": nodes,
            "mask_area": mask_area[nodes].astype(np.float64),
            "rho_cv": rho_cv_node[nodes],
            "knn_dist_mean_rel": km_rel_out,
            "V_cell": ncr_tile["V_cell"].astype(np.float64).values,
            "nc_ratio": ncr_tile["nc_ratio"].astype(np.float64).values,
            "ecc_rel_3d": ecc_rel_3d_out,
            "knn_cell_gap_rel": knn_gap_full[nodes],
            "knn_dist_mean_3d": knn3d_mean_out,
            "knn_dist_mean_3d_rel": knn3d_mean_rel_out,
        }
    )
    return out


def _agg_stats(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {s: float("nan") for s in STAT_NAMES}
    mean = float(np.mean(x))
    std = float(np.std(x))
    denom = abs(mean)
    cv = float(std / denom) if denom > 1e-9 else float("nan")
    qs = np.quantile(x, _QUANTILES)
    p05, p25, p50, p75, p95 = (float(v) for v in qs)
    return {
        "mean": mean,
        "std": std,
        "cv": cv,
        "p05": p05,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p95": p95,
    }


def _aggregate_roi(nuc: pd.DataFrame, scalar_cols: Sequence[str]) -> Dict[str, Any]:
    row: Dict[str, Any] = {"n_nuclei": int(len(nuc))}
    for c in scalar_cols:
        ag = _agg_stats(nuc[c].to_numpy())
        for s, v in ag.items():
            row[f"{c}_{s}"] = v
    return row


def featurize_one_roi(
    roi_key: str,
    ncr_roi: pd.DataFrame,
    path_by_patch: Dict[str, Dict[str, str]],
    directions_2d: int,
    diag_eps: float,
) -> Optional[Dict[str, Any]]:
    """Return three dicts of RoI-level features (f2d, f3d, all) + meta, or None on failure."""
    parts = roi_key.split("/")
    split, class_dir, roi_id = parts[0], parts[1], parts[2]

    frames: List[pd.DataFrame] = []
    label_7 = str(ncr_roi["label_7"].iloc[0]) if "label_7" in ncr_roi.columns else ""
    label_3 = str(ncr_roi["label_3"].iloc[0]) if "label_3" in ncr_roi.columns else ""

    for patch_id, tile_df in ncr_roi.groupby("patch_id", sort=False):
        pid = str(patch_id)
        if pid not in path_by_patch:
            return None
        sp = Path(path_by_patch[pid]["sample_path"])
        pp = Path(path_by_patch[pid]["pred_path"])
        try:
            frames.append(_patch_nucleus_frame(pid, sp, pp, tile_df, directions_2d, diag_eps))
        except Exception:
            return None

    nuc = pd.concat(frames, axis=0, ignore_index=True)
    meta = {
        "roi_key": roi_key,
        "roi_id": roi_id,
        "split": split,
        "class_dir": class_dir,
        "label_7": label_7,
        "label_3": label_3,
    }
    agg_f2d = _aggregate_roi(nuc, F2D_SCALARS)
    agg_f3d = _aggregate_roi(nuc, F3D_SCALARS)
    agg_all = _aggregate_roi(nuc, list(F2D_SCALARS) + list(F3D_SCALARS))
    out: Dict[str, Any] = {"meta": meta, "f2d": agg_f2d, "f3d": agg_f3d, "all": agg_all}
    for tag, cols in F3D_GROUPS.items():
        out[f"f2d_{tag}"] = _aggregate_roi(nuc, list(F2D_SCALARS) + list(cols))
    return out


def _featurize_batch(
    batch: List[Tuple[str, pd.DataFrame]],
    path_by_patch: Dict[str, Dict[str, str]],
    directions_2d: int,
    diag_eps: float,
) -> Tuple[List[Dict[str, Any]], int]:
    ok: List[Dict[str, Any]] = []
    n_fail = 0
    for roi_key, sub in batch:
        r = featurize_one_roi(roi_key, sub, path_by_patch, directions_2d, diag_eps)
        if r is None:
            n_fail += 1
            continue
        ok.append(r)
    return ok, n_fail


def _chunked(xs: List[Any], n: int) -> List[List[Any]]:
    if n <= 0:
        return [xs]
    return [xs[i : i + n] for i in range(0, len(xs), n)]


def run_featurize(cfg_path: Path, *, workers: int) -> Dict[str, Any]:
    raw = load_config(cfg_path)
    out_root = map_project_path(Path(raw["out_root"]).expanduser()).resolve()
    dirs = Dirs.make(out_root)
    logger = setup_logging(dirs.logs, LOGGER_NAME)

    ncr_path = map_project_path(Path(raw["ncr_parquet"]).expanduser()).resolve()
    pred_index = resolve_pred_index_parquet(str(raw["pred_index_parquet"]))
    directions_2d = int(raw.get("directions_2d", 36))
    diag_eps = float(raw.get("diag_eps", 1.0e-3))
    num_workers = int(workers or raw.get("num_workers", 32))

    logger.info("featurize start ncr=%s pred_index=%s out=%s", ncr_path, pred_index, out_root)
    t0 = time.perf_counter()

    need_ncr_cols = [
        "patch_id",
        "node_idx",
        "split",
        "class_dir",
        "label_7",
        "label_3",
        "V_cell",
        "nc_ratio",
        "r1",
        "r2",
        "r3",
    ]
    ncr = pd.read_parquet(ncr_path, columns=need_ncr_cols)
    ncr["roi_key"] = ncr["patch_id"].map(roi_key_from_patch_id)

    idx = pd.read_parquet(
        pred_index,
        columns=["patch_id", "sample_path", "pred_path", "split", "class_dir", "roi_id"],
    )
    path_by_patch: Dict[str, Dict[str, str]] = {}
    for r in idx.to_dict(orient="records"):
        path_by_patch[str(r["patch_id"])] = {
            "sample_path": str(r["sample_path"]),
            "pred_path": str(r["pred_path"]),
        }

    grouped = list(ncr.groupby("roi_key", sort=False))
    batches = _chunked(grouped, max(1, len(grouped) // max(num_workers * 4, 1)))
    batch_args: List[
        Tuple[List[Tuple[str, pd.DataFrame]], Dict[str, Dict[str, str]], int, float]
    ] = []
    for b in batches:
        batch_args.append((b, path_by_patch, directions_2d, diag_eps))

    rows_f2d: List[Dict[str, Any]] = []
    rows_f3d: List[Dict[str, Any]] = []
    rows_all: List[Dict[str, Any]] = []
    rows_f2d_vol: List[Dict[str, Any]] = []
    rows_f2d_ecc: List[Dict[str, Any]] = []
    rows_f2d_pack: List[Dict[str, Any]] = []
    n_fail = 0

    if num_workers <= 1:
        for ba in batch_args:
            ok, nf = _featurize_batch(ba[0], ba[1], ba[2], ba[3])
            n_fail += nf
            for item in ok:
                rows_f2d.append({**item["meta"], **item["f2d"]})
                rows_f3d.append({**item["meta"], **item["f3d"]})
                rows_all.append({**item["meta"], **item["all"]})
                rows_f2d_vol.append({**item["meta"], **item["f2d_vol"]})
                rows_f2d_ecc.append({**item["meta"], **item["f2d_ecc"]})
                rows_f2d_pack.append({**item["meta"], **item["f2d_pack"]})
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs = [ex.submit(_featurize_batch, ba[0], ba[1], ba[2], ba[3]) for ba in batch_args]
            for fut in as_completed(futs):
                ok, nf = fut.result()
                n_fail += nf
                for item in ok:
                    rows_f2d.append({**item["meta"], **item["f2d"]})
                    rows_f3d.append({**item["meta"], **item["f3d"]})
                    rows_all.append({**item["meta"], **item["all"]})
                    rows_f2d_vol.append({**item["meta"], **item["f2d_vol"]})
                    rows_f2d_ecc.append({**item["meta"], **item["f2d_ecc"]})
                    rows_f2d_pack.append({**item["meta"], **item["f2d_pack"]})

    df2 = pd.DataFrame(rows_f2d)
    df3 = pd.DataFrame(rows_f3d)
    dfa = pd.DataFrame(rows_all)
    df2v = pd.DataFrame(rows_f2d_vol)
    df2e = pd.DataFrame(rows_f2d_ecc)
    df2p = pd.DataFrame(rows_f2d_pack)

    p2 = dirs.features / "roi_features_f2d.parquet"
    p3 = dirs.features / "roi_features_f3d.parquet"
    pa = dirs.features / "roi_features_all.parquet"
    p2v = dirs.features / "roi_features_f2d_vol.parquet"
    p2e = dirs.features / "roi_features_f2d_ecc.parquet"
    p2p = dirs.features / "roi_features_f2d_pack.parquet"
    df2.to_parquet(p2, index=False)
    df3.to_parquet(p3, index=False)
    dfa.to_parquet(pa, index=False)
    df2v.to_parquet(p2v, index=False)
    df2e.to_parquet(p2e, index=False)
    df2p.to_parquet(p2p, index=False)

    dim_cfg = raw.get("dim_control") or {}
    dim_meta: Optional[Dict[str, Any]] = None
    p2dummy: Optional[Path] = None
    if bool(dim_cfg.get("enable", False)):
        rp_seed = int(dim_cfg.get("rp_seed", 0))
        df_dummy, dim_meta = _build_f2d_dummy_df(df2, df3, rp_seed=rp_seed)
        p2dummy = dirs.features / "roi_features_f2d_dummy.parquet"
        df_dummy.to_parquet(p2dummy, index=False)
        logger.info(
            "f2d_dummy written d2=%s d3=%s path=%s",
            dim_meta.get("d2"),
            dim_meta.get("d3"),
            p2dummy,
        )

    elapsed = time.perf_counter() - t0
    manifest = {
        "stage": "featurize",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": str(cfg_path),
        "ncr_parquet": str(ncr_path),
        "pred_index_parquet": str(pred_index),
        "out_root": str(out_root),
        "n_rois_ok": int(len(df2)),
        "n_rois_failed": int(n_fail),
        "elapsed_s": round(float(elapsed), 3),
        "f2d_scalars": list(F2D_SCALARS),
        "f3d_scalars": list(F3D_SCALARS),
        "stat_names": list(STAT_NAMES),
        "diag_eps": float(diag_eps),
        "outputs": {
            "f2d": str(p2),
            "f3d": str(p3),
            "all": str(pa),
            "f2d_vol": str(p2v),
            "f2d_ecc": str(p2e),
            "f2d_pack": str(p2p),
        },
    }
    if p2dummy is not None:
        manifest["outputs"]["f2d_dummy"] = str(p2dummy)
    if dim_meta is not None:
        manifest["dim_control"] = dim_meta
    (dirs.meta / "featurize_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("featurize done rois=%d failed=%d elapsed=%.1fs", len(df2), n_fail, elapsed)
    return manifest
