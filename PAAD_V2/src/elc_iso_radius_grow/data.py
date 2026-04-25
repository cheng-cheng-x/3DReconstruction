from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .io import (
    copy_data_tree_if_needed,
    ensure_elc_iso_radius_grow_dirs,
    has_data_cache,
    resolve_elc_iso_radius_grow_workspace,
    resolve_image_path,
    resolve_run_root,
    symlink_data_tree_if_possible,
    symlink_densityz_data_if_possible,
    symlink_layer_continuation_data_if_possible,
)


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


def ray_lengths_for_label(mask: np.ndarray, label_id: int, cx: float, cy: float, ang: np.ndarray) -> np.ndarray:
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


def _split_index(index_df: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dcfg = cfg["elc_iso_radius_grow"]["data"]
    r_train = float(dcfg.get("split_ratio_train", 0.8))
    r_val = float(dcfg.get("split_ratio_val", 0.1))
    r_test = float(dcfg.get("split_ratio_test", 0.1))
    s = r_train + r_val + r_test
    if abs(s - 1.0) > 1e-6:
        r_train, r_val, r_test = r_train / s, r_val / s, r_test / s

    n = int(len(index_df))
    if n == 0:
        return index_df.copy(), index_df.copy(), index_df.copy()

    rng = np.random.default_rng(int(dcfg.get("split_seed", cfg.get("seed", 42))))
    perm = rng.permutation(n)
    n_train = int(round(n * r_train))
    n_val = int(round(n * r_val))
    n_train = min(max(n_train, 1), n - 2) if n >= 3 else max(1, n - 1)
    n_val = min(max(n_val, 1), n - n_train - 1) if n - n_train >= 2 else max(0, n - n_train)
    n_test = n - n_train - n_val

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    train_df = index_df.iloc[np.sort(train_idx)].reset_index(drop=True)
    val_df = index_df.iloc[np.sort(val_idx)].reset_index(drop=True)
    test_df = index_df.iloc[np.sort(test_idx)].reset_index(drop=True)
    return train_df, val_df, test_df


def _save_split_tables(
    dirs, index_all: pd.DataFrame, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Dict[str, Any]
) -> pd.DataFrame:
    dirs.data.mkdir(parents=True, exist_ok=True)
    index_all.to_parquet(dirs.data / "index_all.parquet", index=False)
    index_all.to_csv(dirs.data / "index_all.csv", index=False)
    train_df.to_parquet(dirs.data / "index_train.parquet", index=False)
    train_df.to_csv(dirs.data / "index_train.csv", index=False)
    val_df.to_parquet(dirs.data / "index_val.parquet", index=False)
    val_df.to_csv(dirs.data / "index_val.csv", index=False)
    test_df.to_parquet(dirs.data / "index_test.parquet", index=False)
    test_df.to_csv(dirs.data / "index_test.csv", index=False)

    smoke_n = int(cfg["elc_iso_radius_grow"]["data"].get("smoke_patches", 200))
    if len(train_df) > 0:
        rng = np.random.default_rng(int(cfg.get("seed", 42)))
        k = min(smoke_n, len(train_df))
        pick = np.sort(rng.choice(len(train_df), size=k, replace=False))
        smoke_df = train_df.iloc[pick].reset_index(drop=True)
    else:
        smoke_df = train_df.copy()
    smoke_df.to_parquet(dirs.data / "index_smoke.parquet", index=False)
    smoke_df.to_csv(dirs.data / "index_smoke.csv", index=False)

    summary = {
        "n_all": int(len(index_all)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "n_smoke": int(len(smoke_df)),
        "split_ratio_train": float(cfg["elc_iso_radius_grow"]["data"].get("split_ratio_train", 0.8)),
        "split_ratio_val": float(cfg["elc_iso_radius_grow"]["data"].get("split_ratio_val", 0.1)),
        "split_ratio_test": float(cfg["elc_iso_radius_grow"]["data"].get("split_ratio_test", 0.1)),
        "split_seed": int(cfg["elc_iso_radius_grow"]["data"].get("split_seed", cfg.get("seed", 42))),
    }
    (dirs.data / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return smoke_df


def _build_from_masks(cfg: Dict[str, Any], run_id: str, dirs, logger) -> Dict[str, Any]:
    zcfg = cfg["elc_iso_radius_grow"]
    m = int(zcfg["directions_2d"])
    graph_k = int(zcfg["graph_k"])

    run_root = resolve_run_root(cfg, run_id)
    manifest = pd.read_csv(Path(str(cfg["manifest_path"])))
    manifest = manifest.drop_duplicates(subset=["patch_id"]).reset_index(drop=True)
    masks_root = run_root / "Cellpose" / "masks_npy"

    ang = angles_2d(m)
    dirs.root.mkdir(parents=True, exist_ok=True)
    np.save(dirs.root / "angles2d.npy", ang, allow_pickle=False)

    # Avoid FileExistsError when dirs.data is a symlink to an existing cache tree.
    if not dirs.data.exists():
        dirs.data.mkdir(parents=True, exist_ok=True)
    sample_dir = dirs.data / "samples"
    if not sample_dir.exists():
        sample_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for i, row in manifest.iterrows():
        patch_id = str(row["patch_id"])
        try:
            mask_path = masks_root / f"{patch_id.replace('/', '__')}.npy"
            if not mask_path.exists():
                raise FileNotFoundError(f"mask missing: {mask_path}")
            mask = np.load(mask_path, allow_pickle=False)
            if mask.ndim != 2:
                mask = np.squeeze(mask)
            mask = np.asarray(mask, dtype=np.int32)

            labels, cx, cy = mask_centers(mask)
            if labels.size == 0:
                raise RuntimeError("no foreground labels")
            rho = np.stack(
                [ray_lengths_for_label(mask=mask, label_id=int(lab), cx=float(x), cy=float(y), ang=ang) for lab, x, y in zip(labels, cx, cy)],
                axis=0,
            ).astype(np.float32)
            xy = np.stack([cx, cy], axis=1).astype(np.float32)
            src, dst = build_knn_edges(xy=xy, k=graph_k)
            patch_size = float(row.get("patch_size", cfg.get("patch_size", 1000)))
            dx = (xy[dst, 0] - xy[src, 0]) / max(patch_size, 1.0)
            dy = (xy[dst, 1] - xy[src, 1]) / max(patch_size, 1.0)
            dist = np.sqrt(dx * dx + dy * dy).astype(np.float32)
            edge_feat = np.stack([dx.astype(np.float32), dy.astype(np.float32), dist], axis=1)
            areas = np.array([np.sum(mask == int(lab)) for lab in labels], dtype=np.float32)

            out_npz = sample_dir / f"{patch_id}.npz"
            np.savez_compressed(
                out_npz,
                patch_id=np.array(patch_id),
                xy=xy,
                rho2d=rho,
                label_id=labels.astype(np.int64),
                mask_area=areas,
                edge_src=src.astype(np.int64),
                edge_dst=dst.astype(np.int64),
                edge_feat=edge_feat.astype(np.float32),
            )
            rows.append(
                {
                    "patch_id": patch_id,
                    "sample_path": str(out_npz),
                    "n_nodes": int(xy.shape[0]),
                    "n_edges": int(src.shape[0]),
                    "image_path": str(resolve_image_path(str(row.get("image_path", "")))),
                    "mask_path": str(mask_path),
                }
            )
            if i < 5 or (i + 1) % 500 == 0:
                logger.info("build split patch %d/%d id=%s nodes=%d edges=%d", i + 1, len(manifest), patch_id, xy.shape[0], src.shape[0])
        except Exception as e:
            fail_rows.append({"patch_id": patch_id, "error": str(e)})

    index_all = pd.DataFrame(rows)
    pd.DataFrame(fail_rows).to_csv(dirs.meta / "build_failures.csv", index=False)

    train_df, val_df, test_df = _split_index(index_df=index_all, cfg=cfg)
    smoke_df = _save_split_tables(dirs=dirs, index_all=index_all, train_df=train_df, val_df=val_df, test_df=test_df, cfg=cfg)

    summary = {
        "run_id": run_id,
        "run_root": str(run_root),
        "n_total": int(len(manifest)),
        "n_success": int(len(index_all)),
        "n_failed": int(len(fail_rows)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "n_smoke": int(len(smoke_df)),
        "index_path": str(dirs.data / "index_all.parquet"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "skipped_build": False,
        "copied_from_ellipsoid": False,
        "source": "mask+manifest",
    }
    (dirs.meta / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "build-ellipsoid-layer-continuation-data done success=%d failed=%d train=%d val=%d test=%d",
        len(index_all),
        len(fail_rows),
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return summary


def _build_from_ellipsoid_cache(cfg: Dict[str, Any], run_root: Path, dirs, logger) -> Dict[str, Any] | None:
    # Prefer reusing the already-built Ellipsoid_Layer_Continuation/Data since the
    # IsoRadiusGrow variant consumes the exact same graph inputs.
    candidate_dirs = [
        run_root / "Ellipsoid_Layer_Continuation" / "Data",
        run_root / "Ellipsoid_Local_Packing_DensityZ" / "Data",
        run_root / "Ellipsoid_Local_Packing_Axis" / "Data",
        run_root / "Ellipsoid_Local_Packing" / "Data",
        run_root / "Ellipsoid_Z0_NucZSpread" / "Data",
        run_root / "Ellipsoid_Z0_MultiHead_NucZSoft" / "Data",
        run_root / "Ellipsoid_ZFix_Split" / "Data",
        run_root / "Ellipsoid" / "Data",
    ]
    old_data = None
    for c in candidate_dirs:
        if c.resolve() == dirs.data.resolve():
            continue
        if not c.exists():
            continue
        if (c / "index_all.parquet").exists() and (c / "samples").exists():
            old_data = c
            break
        if (c / "index.parquet").exists() and (c / "samples").exists():
            old_data = c
            break
    if old_data is None:
        return None

    t0 = time.perf_counter()
    prefer_symlink = bool(cfg["elc_iso_radius_grow"]["data"].get("prefer_symlink", True))
    if prefer_symlink:
        if symlink_data_tree_if_possible(src_data_dir=old_data, dst_data_dir=dirs.data):
            all_df = pd.read_parquet(dirs.data / "index_all.parquet")
            train_df = pd.read_parquet(dirs.data / "index_train.parquet")
            val_df = pd.read_parquet(dirs.data / "index_val.parquet")
            test_df = pd.read_parquet(dirs.data / "index_test.parquet")
            smoke_df = pd.read_parquet(dirs.data / "index_smoke.parquet") if (dirs.data / "index_smoke.parquet").exists() else train_df.head(0)
            summary = {
                "run_id": run_root.name,
                "run_root": str(run_root),
                "n_total": int(len(all_df)),
                "n_success": int(len(all_df)),
                "n_failed": 0,
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "n_test": int(len(test_df)),
                "n_smoke": int(len(smoke_df)),
                "index_path": str(dirs.data / "index_all.parquet"),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "skipped_build": True,
                "copied_from_ellipsoid": False,
                "source": f"symlink->{old_data}",
            }
            (dirs.meta / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            logger.info("build-ellipsoid-layer-continuation-data symlinked Data to %s", str(old_data))
            return summary

    dirs.data.mkdir(parents=True, exist_ok=True)
    ok = copy_data_tree_if_needed(src_data_dir=old_data, dst_data_dir=dirs.data)
    if not ok and not (dirs.data / "index.parquet").exists() and not (dirs.data / "index_all.parquet").exists():
        return None

    if (dirs.data / "index_all.parquet").exists():
        index_all = pd.read_parquet(dirs.data / "index_all.parquet")
        train_df = pd.read_parquet(dirs.data / "index_train.parquet") if (dirs.data / "index_train.parquet").exists() else pd.DataFrame()
        val_df = pd.read_parquet(dirs.data / "index_val.parquet") if (dirs.data / "index_val.parquet").exists() else pd.DataFrame()
        test_df = pd.read_parquet(dirs.data / "index_test.parquet") if (dirs.data / "index_test.parquet").exists() else pd.DataFrame()
        if train_df.empty or val_df.empty or test_df.empty:
            train_df, val_df, test_df = _split_index(index_df=index_all, cfg=cfg)
            smoke_df = _save_split_tables(dirs=dirs, index_all=index_all, train_df=train_df, val_df=val_df, test_df=test_df, cfg=cfg)
        else:
            smoke_df = pd.read_parquet(dirs.data / "index_smoke.parquet") if (dirs.data / "index_smoke.parquet").exists() else train_df.head(0)

        summary = {
            "run_id": run_root.name,
            "run_root": str(run_root),
            "n_total": int(len(index_all)),
            "n_success": int(len(index_all)),
            "n_failed": 0,
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "n_smoke": int(len(smoke_df)),
            "index_path": str(dirs.data / "index_all.parquet"),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "skipped_build": True,
            "copied_from_ellipsoid": True,
            "source": str(old_data),
        }
        (dirs.meta / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.info("build-ellipsoid-layer-continuation-data reused split cache from %s", str(old_data))
        return summary

    if (dirs.data / "index.parquet").exists():
        index_all = pd.read_parquet(dirs.data / "index.parquet")
        index_all = index_all[["patch_id", "sample_path", "n_nodes", "n_edges", "image_path", "mask_path"]].copy()
        train_df, val_df, test_df = _split_index(index_df=index_all, cfg=cfg)
        smoke_df = _save_split_tables(dirs=dirs, index_all=index_all, train_df=train_df, val_df=val_df, test_df=test_df, cfg=cfg)

        summary = {
            "run_id": run_root.name,
            "run_root": str(run_root),
            "n_total": int(len(index_all)),
            "n_success": int(len(index_all)),
            "n_failed": 0,
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "n_smoke": int(len(smoke_df)),
            "index_path": str(dirs.data / "index_all.parquet"),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "skipped_build": True,
            "copied_from_ellipsoid": True,
            "source": str(old_data),
        }
        (dirs.meta / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.info("build-ellipsoid-layer-continuation-data copied from %s and generated splits", str(old_data))
        return summary
    return None


def run_build_elc_iso_radius_grow_data(cfg: Dict[str, Any], run_id: str, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    workspace = resolve_elc_iso_radius_grow_workspace(cfg, run_id)
    dirs = ensure_elc_iso_radius_grow_dirs(workspace)

    zcfg = cfg["elc_iso_radius_grow"]
    dcfg = zcfg["data"]
    reuse_if_exists = bool(dcfg.get("reuse_if_exists", True))
    copy_from_ellipsoid = bool(dcfg.get("copy_from_ellipsoid_if_exists", True))

    if reuse_if_exists and dirs.data.exists() and has_data_cache(dirs.data):
        all_df = pd.read_parquet(dirs.data / "index_all.parquet")
        train_df = pd.read_parquet(dirs.data / "index_train.parquet")
        val_df = pd.read_parquet(dirs.data / "index_val.parquet")
        test_df = pd.read_parquet(dirs.data / "index_test.parquet")
        smoke_df = pd.read_parquet(dirs.data / "index_smoke.parquet")
        summary = {
            "run_id": run_id,
            "run_root": str(run_root),
            "workspace_root": str(workspace),
            "n_total": int(len(all_df)),
            "n_success": int(len(all_df)),
            "n_failed": 0,
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "n_smoke": int(len(smoke_df)),
            "index_path": str(dirs.data / "index_all.parquet"),
            "elapsed_s": 0.0,
            "skipped_build": True,
            "copied_from_ellipsoid": False,
            "source": "Ellipsoid_Layer_Continuation_IsoRadiusGrow/Data",
        }
        (dirs.meta / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.info("build-ellipsoid-layer-continuation-data skipped: cache hit in Ellipsoid_Layer_Continuation_IsoRadiusGrow/Data")
        return summary

    if copy_from_ellipsoid:
        # Fast path: reuse the already-built Ellipsoid_Layer_Continuation/Data via symlink
        # (same model inputs as the new IsoRadiusGrow variant). Falls back to the DensityZ
        # source for legacy runs where ELC/Data does not exist.
        symlink_source: Path | None = None
        if bool(dcfg.get("prefer_symlink", True)):
            if symlink_layer_continuation_data_if_possible(run_root=run_root, dst_data_dir=dirs.data):
                symlink_source = run_root / "Ellipsoid_Layer_Continuation" / "Data"
            elif symlink_densityz_data_if_possible(run_root=run_root, dst_data_dir=dirs.data):
                symlink_source = run_root / "Ellipsoid_Local_Packing_DensityZ" / "Data"
        if symlink_source is not None:
            all_df = pd.read_parquet(dirs.data / "index_all.parquet")
            train_df = pd.read_parquet(dirs.data / "index_train.parquet")
            val_df = pd.read_parquet(dirs.data / "index_val.parquet")
            test_df = pd.read_parquet(dirs.data / "index_test.parquet")
            smoke_df = pd.read_parquet(dirs.data / "index_smoke.parquet") if (dirs.data / "index_smoke.parquet").exists() else train_df.head(0)
            summary = {
                "run_id": run_id,
                "run_root": str(run_root),
                "workspace_root": str(workspace),
                "n_total": int(len(all_df)),
                "n_success": int(len(all_df)),
                "n_failed": 0,
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "n_test": int(len(test_df)),
                "n_smoke": int(len(smoke_df)),
                "index_path": str(dirs.data / "index_all.parquet"),
                "elapsed_s": 0.0,
                "skipped_build": True,
                "copied_from_ellipsoid": False,
                "source": f"symlink->{symlink_source}",
            }
            (dirs.meta / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            logger.info("build-elc-iso-radius-grow-data symlinked Data to %s", str(symlink_source))
            return summary

        copied = _build_from_ellipsoid_cache(cfg=cfg, run_root=run_root, dirs=dirs, logger=logger)
        if copied is not None:
            return copied

    logger.info("build-ellipsoid-layer-continuation-data fallback to full build from mask+manifest")
    return _build_from_masks(cfg=cfg, run_id=run_id, dirs=dirs, logger=logger)
