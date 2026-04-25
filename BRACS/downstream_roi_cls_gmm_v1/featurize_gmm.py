"""Build RoI-level GMM-encoded feature tables (f2d / f2d_dummy / all)."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from Code.BRACS.downstream_roi_cls_v1.featurize import (
    F2D_SCALARS,
    F3D_SCALARS,
    _patch_nucleus_frame,
    roi_key_from_patch_id,
)

from .io_utils import Dirs, load_config, map_project_path, resolve_pred_index_parquet, setup_logging

LOGGER_NAME = "bracs.downstream_roi_cls_gmm_v1"

META_COLS = ("roi_key", "roi_id", "split", "class_dir", "label_7", "label_3", "n_nuclei")
LOG_EPS = 1e-6
DUMMY_NAMES = [f"dummy_{j}" for j in range(1, 7)]


def _chunked(xs: List[Any], n: int) -> List[List[Any]]:
    if n <= 0:
        return [xs]
    return [xs[i : i + n] for i in range(0, len(xs), n)]


def collect_roi_nuclei(
    roi_key: str,
    ncr_roi: pd.DataFrame,
    path_by_patch: Dict[str, Dict[str, str]],
    directions_2d: int,
    diag_eps: float,
) -> Optional[pd.DataFrame]:
    parts = roi_key.split("/")
    if len(parts) < 3:
        return None
    split, class_dir, roi_id = parts[0], parts[1], parts[2]
    frames: List[pd.DataFrame] = []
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
    if not frames:
        return None
    nuc = pd.concat(frames, axis=0, ignore_index=True)
    nuc["roi_key"] = roi_key
    nuc["roi_id"] = roi_id
    nuc["split"] = split
    nuc["class_dir"] = class_dir
    label_7 = str(ncr_roi["label_7"].iloc[0]) if "label_7" in ncr_roi.columns else ""
    label_3 = str(ncr_roi["label_3"].iloc[0]) if "label_3" in ncr_roi.columns else ""
    nuc["label_7"] = label_7
    nuc["label_3"] = label_3
    return nuc


def _decide_nc_ratio_mode(nc_train: np.ndarray) -> str:
    x = np.asarray(nc_train, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return "log"
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    delta = 1e-4
    if lo > delta and hi < 1.0 - delta:
        return "logit"
    return "log"


def _transform_scalar(name: str, x: np.ndarray, *, nc_mode: str, dummy_tf: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if name.startswith("dummy_"):
        if dummy_tf == "identity":
            return x
        return np.arcsinh(x)
    if name in {
        "mask_area",
        "rho_cv",
        "knn_dist_mean_rel",
        "V_cell",
        "ecc_rel_3d",
        "knn_dist_mean_3d",
        "knn_dist_mean_3d_rel",
    }:
        return np.log(np.clip(x, LOG_EPS, None) + LOG_EPS)
    if name == "nc_ratio":
        if nc_mode == "logit":
            xc = np.clip(x, 1e-4, 1.0 - 1e-4)
            return np.log(xc / (1.0 - xc))
        return np.log(np.clip(x, LOG_EPS, None) + LOG_EPS)
    if name == "knn_cell_gap_rel":
        return np.arcsinh(x)
    return x


def _gmm_phi_sorted(
    z: np.ndarray,
    *,
    n_components: int,
    min_n: int,
    reg_covar: float,
    n_init: int,
    rng_key: int,
) -> np.ndarray:
    K = int(n_components)
    out_dim = 3 * K
    z = np.asarray(z, dtype=np.float64).ravel()
    z = z[np.isfinite(z)]
    if z.size < int(min_n):
        return np.full(out_dim, np.nan, dtype=np.float64)
    X1 = z.reshape(-1, 1)
    gmm = GaussianMixture(
        n_components=K,
        covariance_type="full",
        reg_covar=float(reg_covar),
        max_iter=400,
        n_init=int(n_init),
        random_state=int(rng_key) % (2**31 - 2) + 1,
    )
    try:
        gmm.fit(X1)
    except Exception:
        return np.full(out_dim, np.nan, dtype=np.float64)
    means = gmm.means_.ravel()
    order = np.argsort(means)
    pi = gmm.weights_[order]
    mu = gmm.means_.ravel()[order]
    covs = gmm.covariances_[order]
    sig = np.sqrt(np.maximum(covs[:, 0, 0], 1e-20))
    log_sig = np.log(sig)
    return np.concatenate([pi, mu, log_sig]).astype(np.float64)


def _phi_feature_names(fname: str, n_components: int) -> List[str]:
    K = int(n_components)
    names: List[str] = []
    for k in range(1, K + 1):
        names.append(f"gmm__{fname}__pi{k}")
    for k in range(1, K + 1):
        names.append(f"gmm__{fname}__mu{k}")
    for k in range(1, K + 1):
        names.append(f"gmm__{fname}__logsig{k}")
    return names


def _roi_gmm_row(
    meta: Dict[str, Any],
    nuc: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    n_components: int,
    nc_mode: str,
    dummy_tf: str,
    min_n: int,
    reg_covar: float,
    n_init: int,
    gmm_base_seed: int,
) -> Dict[str, Any]:
    row: Dict[str, Any] = dict(meta)
    row["n_nuclei"] = int(len(nuc))
    for fi, fname in enumerate(feature_names):
        col = fname if fname in nuc.columns else None
        if col is None:
            for c in _phi_feature_names(fname, n_components):
                row[c] = float("nan")
            continue
        z = _transform_scalar(fname, nuc[col].to_numpy(dtype=np.float64), nc_mode=nc_mode, dummy_tf=dummy_tf)
        rk = str(meta.get("roi_key", ""))
        rng_key = (hash((rk, fname)) ^ int(gmm_base_seed)) % (2**30)
        phi = _gmm_phi_sorted(
            z,
            n_components=n_components,
            min_n=min_n,
            reg_covar=reg_covar,
            n_init=n_init,
            rng_key=rng_key,
        )
        for c, v in zip(_phi_feature_names(fname, n_components), phi):
            row[c] = float(v)
    return row


def _batch_encode(
    batch: List[Tuple[str, pd.DataFrame]],
    path_by_patch: Dict[str, Dict[str, str]],
    directions_2d: int,
    diag_eps: float,
    scaler: StandardScaler,
    R: np.ndarray,
    nc_mode: str,
    dummy_tf: str,
    min_n: int,
    reg_covar: float,
    n_init: int,
    gmm_base_seed: int,
    n_components: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    rows_f2d: List[Dict[str, Any]] = []
    rows_all: List[Dict[str, Any]] = []
    rows_dum: List[Dict[str, Any]] = []
    n_fail = 0
    f2d_names = list(F2D_SCALARS)
    all_names = list(F2D_SCALARS) + list(F3D_SCALARS)
    dum_names = list(F2D_SCALARS) + DUMMY_NAMES

    for roi_key, sub in batch:
        nuc = collect_roi_nuclei(roi_key, sub, path_by_patch, int(directions_2d), float(diag_eps))
        if nuc is None or len(nuc) == 0:
            n_fail += 1
            continue
        X2 = nuc[list(F2D_SCALARS)].to_numpy(dtype=np.float64)
        Xt = scaler.transform(X2)
        Zd = Xt @ R
        for j, name in enumerate(DUMMY_NAMES):
            nuc[name] = Zd[:, j]

        parts = str(roi_key).split("/")
        meta = {
            "roi_key": roi_key,
            "roi_id": parts[2] if len(parts) > 2 else "",
            "split": parts[0],
            "class_dir": parts[1] if len(parts) > 1 else "",
            "label_7": str(nuc["label_7"].iloc[0]),
            "label_3": str(nuc["label_3"].iloc[0]),
        }
        rows_f2d.append(
            _roi_gmm_row(
                meta,
                nuc,
                f2d_names,
                n_components=n_components,
                nc_mode=nc_mode,
                dummy_tf=dummy_tf,
                min_n=min_n,
                reg_covar=reg_covar,
                n_init=n_init,
                gmm_base_seed=gmm_base_seed,
            )
        )
        rows_all.append(
            _roi_gmm_row(
                meta,
                nuc,
                all_names,
                n_components=n_components,
                nc_mode=nc_mode,
                dummy_tf=dummy_tf,
                min_n=min_n,
                reg_covar=reg_covar,
                n_init=n_init,
                gmm_base_seed=gmm_base_seed,
            )
        )
        rows_dum.append(
            _roi_gmm_row(
                meta,
                nuc,
                dum_names,
                n_components=n_components,
                nc_mode=nc_mode,
                dummy_tf=dummy_tf,
                min_n=min_n,
                reg_covar=reg_covar,
                n_init=n_init,
                gmm_base_seed=gmm_base_seed,
            )
        )
    return rows_f2d, rows_all, rows_dum, n_fail


def run_featurize_gmm(cfg_path: Path, *, workers: int) -> Dict[str, Any]:
    raw = load_config(cfg_path)
    out_root = map_project_path(Path(raw["out_root"]).expanduser()).resolve()
    dirs = Dirs.make(out_root)
    logger = setup_logging(dirs.logs, LOGGER_NAME)

    ncr_path = map_project_path(Path(raw["ncr_parquet"]).expanduser()).resolve()
    pred_index = resolve_pred_index_parquet(str(raw["pred_index_parquet"]))
    directions_2d = int(raw.get("directions_2d", 36))
    diag_eps = float(raw.get("diag_eps", 1.0e-3))
    num_workers = int(workers or raw.get("num_workers", 32))
    gmm_cfg = raw.get("gmm") or {}
    min_n = int(gmm_cfg.get("min_samples_per_roi_feature", 10))
    gmm_seed = int(gmm_cfg.get("gmm_seed", 0))
    reg_covar = float(gmm_cfg.get("reg_covar", 1e-6))
    n_init = int(gmm_cfg.get("n_init", 10))
    n_components = int(gmm_cfg.get("n_components", 3))
    if n_components < 1:
        raise ValueError("gmm.n_components must be >= 1")
    dum_cfg = raw.get("gmm_dummy") or {}
    rp_seed = int(dum_cfg.get("rp_seed", 0))
    dummy_tf = str(dum_cfg.get("dummy_transform", "asinh"))

    logger.info(
        "gmm featurize start n_components=%d ncr=%s pred_index=%s out=%s",
        n_components,
        ncr_path,
        pred_index,
        out_root,
    )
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

    # --- Pass A: train-only 2D cells for StandardScaler + nc_ratio mode ---
    train_2d_chunks: List[np.ndarray] = []
    train_nc: List[np.ndarray] = []
    for roi_key, sub in grouped:
        if not str(roi_key).startswith("train/"):
            continue
        nuc = collect_roi_nuclei(roi_key, sub, path_by_patch, directions_2d, diag_eps)
        if nuc is None or len(nuc) == 0:
            continue
        train_2d_chunks.append(nuc[list(F2D_SCALARS)].to_numpy(dtype=np.float64))
        train_nc.append(nuc["nc_ratio"].to_numpy(dtype=np.float64))
    if not train_2d_chunks:
        raise RuntimeError("gmm featurize: no train nuclei collected for StandardScaler")
    X_tr = np.vstack(train_2d_chunks)
    scaler = StandardScaler()
    scaler.fit(X_tr)
    nc_mode = _decide_nc_ratio_mode(np.concatenate(train_nc))

    rng = np.random.default_rng(rp_seed)
    R = rng.normal(loc=0.0, scale=1.0 / np.sqrt(3.0), size=(3, 6)).astype(np.float64)

    batches = _chunked(grouped, max(1, len(grouped) // max(num_workers * 4, 1)))
    rows_f2d: List[Dict[str, Any]] = []
    rows_all: List[Dict[str, Any]] = []
    rows_dum: List[Dict[str, Any]] = []
    n_fail = 0

    if num_workers <= 1:
        for b in batches:
            a, c, d, nf = _batch_encode(
                b,
                path_by_patch,
                directions_2d,
                diag_eps,
                scaler,
                R,
                nc_mode,
                dummy_tf,
                min_n,
                reg_covar,
                n_init,
                gmm_seed,
                n_components,
            )
            rows_f2d.extend(a)
            rows_all.extend(c)
            rows_dum.extend(d)
            n_fail += nf
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs = [
                ex.submit(
                    _batch_encode,
                    b,
                    path_by_patch,
                    directions_2d,
                    diag_eps,
                    scaler,
                    R,
                    nc_mode,
                    dummy_tf,
                    min_n,
                    reg_covar,
                    n_init,
                    gmm_seed,
                    n_components,
                )
                for b in batches
            ]
            for fut in as_completed(futs):
                a, c, d, nf = fut.result()
                rows_f2d.extend(a)
                rows_all.extend(c)
                rows_dum.extend(d)
                n_fail += nf

    df_f2d = pd.DataFrame(rows_f2d).sort_values("roi_key", kind="mergesort").reset_index(drop=True)
    df_all = pd.DataFrame(rows_all).sort_values("roi_key", kind="mergesort").reset_index(drop=True)
    df_dum = pd.DataFrame(rows_dum).sort_values("roi_key", kind="mergesort").reset_index(drop=True)

    p_f2d = dirs.features / "roi_features_f2d.parquet"
    p_all = dirs.features / "roi_features_all.parquet"
    p_dum = dirs.features / "roi_features_f2d_dummy.parquet"
    df_f2d.to_parquet(p_f2d, index=False)
    df_all.to_parquet(p_all, index=False)
    df_dum.to_parquet(p_dum, index=False)

    elapsed = time.perf_counter() - t0
    manifest: Dict[str, Any] = {
        "stage": "featurize_gmm",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": str(cfg_path),
        "ncr_parquet": str(ncr_path),
        "pred_index_parquet": str(pred_index),
        "out_root": str(out_root),
        "n_rois_ok": int(len(df_f2d)),
        "n_rois_failed": int(n_fail),
        "elapsed_s": round(float(elapsed), 3),
        "f2d_scalars": list(F2D_SCALARS),
        "f3d_scalars": list(F3D_SCALARS),
        "dummy_cell_scalars": DUMMY_NAMES,
        "nc_ratio_transform": nc_mode,
        "dummy_transform": dummy_tf,
        "standard_scaler": {
            "mean_": scaler.mean_.tolist(),
            "scale_": scaler.scale_.tolist(),
        },
        "R_3x6": R.tolist(),
        "rp_seed": rp_seed,
        "gmm": {
            "n_components": n_components,
            "min_samples_per_roi_feature": min_n,
            "gmm_seed": gmm_seed,
            "reg_covar": reg_covar,
            "n_init": n_init,
        },
        "outputs": {"f2d": str(p_f2d), "f2d_dummy": str(p_dum), "all": str(p_all)},
    }
    (dirs.meta / "featurize_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("gmm featurize done rois=%d failed=%d elapsed=%.1fs", len(df_f2d), n_fail, elapsed)
    return manifest
