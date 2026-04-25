"""Build elc_iso_radius_grow-style graph samples (.npz) from Cellpose window masks.

This is a minimal adaptation of `Code/BRACS/roi_preprocess/build_graph_tiles.py` for
arbitrary-sized windows produced by `stability_predicates`.

Key points:
- `patch_id` is the `window_id` (not split/class/roi/tile stem).
- We keep `ref_patch_size` FIXED to 1000.0 for edge feature normalization to match training.
- Input is `meta/cellpose_windows_index_shard*of*.parquet` plus `meta/windows_manifest.parquet`
  (for window row/col/size and for deriving tile path if needed).
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from .graph_geom import angles_2d, build_knn_edges, mask_centers, ray_lengths_for_label
from .io_utils import Dirs, map_project_path, setup_logging


LOGGER_NAME = "bracs.stability.build_graph_windows"


@dataclass
class RunCfg:
    out_root: Path
    graph_k: int = 8
    directions_2d: int = 36
    ref_patch_size: float = 1000.0
    overwrite: bool = False
    log_run_id: str = ""


def _log_run_id_resolved(raw: Dict[str, Any], log_run_id: Optional[str]) -> str:
    g = raw.get("build_graph_windows", raw)
    return (log_run_id or os.environ.get("BRACS_BUILD_GRAPH_WINDOWS_RUN_ID") or str(g.get("log_run_id", ""))).strip()


def _load_cfg(cfg_path: Path) -> Tuple[RunCfg, Dict[str, Any]]:
    with cfg_path.open("r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi) or {}
    g = raw.get("build_graph_windows", raw) or {}
    out_root = map_project_path(Path(g["out_root"]).expanduser()).resolve()
    cfg = RunCfg(
        out_root=out_root,
        graph_k=int(g.get("graph_k", 8)),
        directions_2d=int(g.get("directions_2d", 36)),
        ref_patch_size=float(g.get("ref_patch_size", 1000.0)),
        overwrite=bool(g.get("overwrite", False)),
        log_run_id=str(g.get("log_run_id", "") or "").strip(),
    )
    return cfg, raw


def _load_cellpose_index(dirs: Dirs) -> pd.DataFrame:
    meta = dirs.meta
    paths = sorted(meta.glob("cellpose_windows_index_shard*of*.parquet"))
    if not paths:
        paths = sorted(meta.glob("cellpose_windows_index_shard*of*.csv"))
    if not paths:
        raise FileNotFoundError(f"no cellpose_windows_index_shard* found under {meta}")
    dfs: List[pd.DataFrame] = []
    for p in paths:
        if p.suffix == ".parquet":
            dfs.append(pd.read_parquet(p))
        else:
            dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)
    if "window_id" not in df.columns:
        raise ValueError("cellpose windows index missing window_id")
    # de-dup
    n0 = len(df)
    df = df.drop_duplicates(subset=["window_id"], keep="first").reset_index(drop=True)
    if len(df) < n0:
        # keep going; duplicates should not happen but are not fatal
        pass
    # ensure needed columns
    for c in ["mask_path", "tile_path", "split", "class_dir", "roi_id", "window_id"]:
        if c not in df.columns:
            raise ValueError(f"cellpose windows index missing column: {c}")
    return df


def _load_windows_manifest(dirs: Dirs) -> pd.DataFrame:
    p = dirs.meta / "windows_manifest.parquet"
    if not p.is_file():
        raise FileNotFoundError(f"missing windows_manifest.parquet: {p}")
    df = pd.read_parquet(p)
    for c in ["window_id", "row", "col", "size", "split", "class_dir", "roi_id"]:
        if c not in df.columns:
            raise ValueError(f"windows_manifest missing column: {c}")
    return df


def _sample_path(dirs: Dirs, *, split: str, class_dir: str, roi_id: str, window_id: str) -> Path:
    return dirs.out_root / "Graph" / "samples" / str(split) / str(class_dir) / str(roi_id) / f"{window_id}.npz"


def _write_failures_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("window_id,error\n", encoding="utf-8")
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _one_window(
    rec: Dict[str, Any],
    *,
    dirs: Dirs,
    ang: np.ndarray,
    graph_k: int,
    ref_patch_size: float,
    directions_2d: int,
    overwrite: bool,
) -> Dict[str, Any]:
    window_id = str(rec["window_id"])
    split = str(rec["split"])
    class_dir = str(rec["class_dir"])
    roi_id = str(rec["roi_id"])

    mask_path = map_project_path(Path(str(rec["mask_path"]))).resolve()
    tile_path = map_project_path(Path(str(rec["tile_path"]))).resolve()

    out_npz = _sample_path(dirs, split=split, class_dir=class_dir, roi_id=roi_id, window_id=window_id)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    if out_npz.exists() and (not overwrite):
        return {
            "ok": True,
            "skipped": True,
            "patch_id": window_id,
            "window_id": window_id,
            "split": split,
            "class_dir": class_dir,
            "roi_id": roi_id,
            "sample_path": str(out_npz),
            "mask_path": str(mask_path),
            "tile_path": str(tile_path),
            "row": int(rec.get("row", 0)),
            "col": int(rec.get("col", 0)),
            "size": int(rec.get("size", -1)),
        }

    if not mask_path.is_file():
        return {"ok": False, "window_id": window_id, "error": f"mask missing: {mask_path}"}

    mask = np.load(mask_path, allow_pickle=False)
    if mask.ndim != 2:
        mask = np.squeeze(mask)
    mask = np.asarray(mask, dtype=np.int32)
    h, w = int(mask.shape[0]), int(mask.shape[1])

    labels, cx, cy = mask_centers(mask)
    if labels.size == 0:
        return {"ok": False, "window_id": window_id, "error": "no_foreground"}

    rho = np.stack(
        [
            ray_lengths_for_label(mask=mask, label_id=int(lab), cx=float(x), cy=float(y), ang=ang)
            for lab, x, y in zip(labels, cx, cy)
        ],
        axis=0,
    ).astype(np.float32)
    if int(rho.shape[1]) != int(directions_2d):
        return {"ok": False, "window_id": window_id, "error": f"rho2d dim mismatch: {rho.shape[1]} vs {directions_2d}"}

    xy = np.stack([cx, cy], axis=1).astype(np.float32)
    src, dst = build_knn_edges(xy=xy, k=int(graph_k))
    ps = max(float(ref_patch_size), 1.0)
    dx = (xy[dst, 0] - xy[src, 0]) / ps
    dy = (xy[dst, 1] - xy[src, 1]) / ps
    dist = np.sqrt(dx * dx + dy * dy).astype(np.float32)
    edge_feat = np.stack([dx.astype(np.float32), dy.astype(np.float32), dist], axis=1)
    areas = np.array([np.sum(mask == int(lab)) for lab in labels], dtype=np.float32)

    # Labels (reuse existing dataset labels from index if present)
    label_7 = str(rec.get("label_7", ""))
    label_3 = str(rec.get("label_3", ""))
    class_idx = int(rec.get("class_idx", -1))

    np.savez_compressed(
        out_npz,
        patch_id=np.array(window_id),
        xy=xy,
        rho2d=rho,
        label_id=labels.astype(np.int64),
        mask_area=areas,
        edge_src=src.astype(np.int64),
        edge_dst=dst.astype(np.int64),
        edge_feat=edge_feat.astype(np.float32),
        image_hw=np.array([h, w], dtype=np.int32),
        ref_patch_size=np.array(float(ref_patch_size), dtype=np.float32),
        class_idx=np.int32(class_idx),
        label_7=np.array(label_7),
        label_3=np.array(label_3),
        window_row=np.int32(int(rec.get("row", 0))),
        window_col=np.int32(int(rec.get("col", 0))),
        window_size=np.int32(int(rec.get("size", w))),
        tile_path=np.array(str(tile_path)),
        mask_path=np.array(str(mask_path)),
    )
    return {
        "ok": True,
        "skipped": False,
        "patch_id": window_id,
        "window_id": window_id,
        "split": split,
        "class_dir": class_dir,
        "roi_id": roi_id,
        "sample_path": str(out_npz),
        "mask_path": str(mask_path),
        "tile_path": str(tile_path),
        "row": int(rec.get("row", 0)),
        "col": int(rec.get("col", 0)),
        "size": int(rec.get("size", w)),
        "n_nodes": int(xy.shape[0]),
        "n_edges": int(src.shape[0]),
        "width": int(w),
        "height": int(h),
    }


def run(cfg_path: Path, *, shard_idx: int, num_shards: int, log_run_id: Optional[str] = None) -> Dict[str, Any]:
    cfg, raw = _load_cfg(cfg_path)
    dirs = Dirs.make(cfg.out_root)
    run_id = _log_run_id_resolved(raw, log_run_id) or f"bgw_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir = dirs.logs / "build_graph_windows" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(log_dir / f"shard{int(shard_idx)}of{int(num_shards)}.log", name=LOGGER_NAME)

    logger.info("build_graph_windows start shard=%d/%d run_id=%s out=%s", shard_idx, num_shards, run_id, dirs.out_root)
    logger.info("graph_k=%d directions_2d=%d ref_patch_size=%.1f overwrite=%s", cfg.graph_k, cfg.directions_2d, cfg.ref_patch_size, cfg.overwrite)

    cp_df = _load_cellpose_index(dirs)
    man_df = _load_windows_manifest(dirs)
    # Join to carry row/col/size into index records; keep cp_df's paths.
    # NOTE: cellpose_windows index rows are derived from windows_tiles_index.csv,
    # which already contains row/col/size. Be robust to suffix collisions.
    if all(c in cp_df.columns for c in ["row", "col", "size"]):
        jdf = cp_df
    else:
        jdf = cp_df.merge(
            man_df[["window_id", "row", "col", "size"]],
            on="window_id",
            how="left",
            validate="one_to_one",
        )
        # handle potential suffix collisions if upstream index unexpectedly had these columns
        for base in ["row", "col", "size"]:
            if base not in jdf.columns:
                if f"{base}_x" in jdf.columns:
                    jdf = jdf.rename(columns={f"{base}_x": base})
                elif f"{base}_y" in jdf.columns:
                    jdf = jdf.rename(columns={f"{base}_y": base})
        if jdf["row"].isna().any() or jdf["col"].isna().any() or jdf["size"].isna().any():
            miss = jdf[jdf["row"].isna() | jdf["col"].isna() | jdf["size"].isna()][["window_id"]].head(5)
            raise RuntimeError(f"missing window geometry after merge, example: {miss.to_dict(orient='records')}")

    jdf = jdf.copy()
    jdf["sample_key"] = jdf["mask_path"].astype(str)
    jdf = jdf.sort_values("sample_key").reset_index(drop=True)
    shard_mask = (jdf.index.values % int(num_shards)) == int(shard_idx)
    sdf = jdf.loc[shard_mask].reset_index(drop=True)

    logger.info("rows shard=%d total=%d shard_rows=%d", shard_idx, len(jdf), len(sdf))

    ang = angles_2d(int(cfg.directions_2d))
    ang_path = dirs.out_root / "Graph" / "angles2d.npy"
    ang_path.parent.mkdir(parents=True, exist_ok=True)
    if int(shard_idx) == 0 and ((not ang_path.exists()) or cfg.overwrite):
        np.save(ang_path, ang, allow_pickle=False)

    ok_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for j, rec in enumerate(sdf.to_dict(orient="records"), start=1):
        r = _one_window(
            rec,
            dirs=dirs,
            ang=ang,
            graph_k=int(cfg.graph_k),
            ref_patch_size=float(cfg.ref_patch_size),
            directions_2d=int(cfg.directions_2d),
            overwrite=bool(cfg.overwrite),
        )
        if r.get("ok"):
            ok_rows.append(r)
        else:
            fail_rows.append(r)
        if j <= 3 or j % 500 == 0 or j == len(sdf):
            logger.info("progress %d/%d ok=%d fail=%d", j, len(sdf), len(ok_rows), len(fail_rows))

    elapsed = time.perf_counter() - t0
    meta_dir = dirs.meta / "build_graph_windows" / run_id
    meta_dir.mkdir(parents=True, exist_ok=True)
    ok_df = pd.DataFrame(ok_rows)
    fail_df = pd.DataFrame(fail_rows)

    out_idx = meta_dir / f"graph_windows_index_shard{int(shard_idx)}of{int(num_shards)}.parquet"
    try:
        ok_df.to_parquet(out_idx, index=False)
        idx_path = out_idx
    except Exception:
        idx_path = out_idx.with_suffix(".csv")
        ok_df.to_csv(idx_path, index=False)

    fail_csv = meta_dir / f"graph_windows_failures_shard{int(shard_idx)}of{int(num_shards)}.csv"
    _write_failures_csv(fail_csv, fail_rows)

    summary = {
        "run_id": run_id,
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "n_total": int(len(jdf)),
        "n_shard": int(len(sdf)),
        "n_ok": int(len(ok_rows)),
        "n_fail": int(len(fail_rows)),
        "n_skipped": int(len([x for x in ok_rows if x.get("skipped")])),
        "elapsed_s": round(float(elapsed), 3),
        "index_path": str(idx_path),
        "failures_csv": str(fail_csv),
        "angles2d_path": str(ang_path),
        "ref_patch_size": float(cfg.ref_patch_size),
        "directions_2d": int(cfg.directions_2d),
        "graph_k": int(cfg.graph_k),
    }
    (meta_dir / f"graph_windows_summary_shard{int(shard_idx)}of{int(num_shards)}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("build_graph_windows done: %s", json.dumps(summary, ensure_ascii=False))
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Build graph samples from Cellpose window masks (sharded)")
    p.add_argument("-c", "--config", type=str, required=True)
    p.add_argument("--shard-idx", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--log-run-id", type=str, default="")
    args = p.parse_args(argv)
    if args.log_run_id:
        os.environ["BRACS_BUILD_GRAPH_WINDOWS_RUN_ID"] = str(args.log_run_id)
    run(Path(args.config).resolve(), shard_idx=int(args.shard_idx), num_shards=int(args.num_shards), log_run_id=str(args.log_run_id) if args.log_run_id else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

