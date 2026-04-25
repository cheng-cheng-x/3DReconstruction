"""Build elc_iso_radius_grow-style .npz from Cellpose mask .npy (per 1000x1000 tile)."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from .graph_geom import angles_2d, build_knn_edges, mask_centers, ray_lengths_for_label

LOGGER = logging.getLogger("bracs.roi_preprocess.build_graph_tiles")


def class_idx_from_class_dir(class_dir: str) -> int:
    s = str(class_dir).split("_", 1)[0]
    return int(s)


def _load_cellpose_index(out_root: Path) -> pd.DataFrame:
    meta = out_root / "meta"
    paths = sorted(meta.glob("cellpose_tiles_index_shard*of*.parquet"))
    if not paths:
        paths = sorted(meta.glob("cellpose_tiles_index_shard*of*.csv"))
    if not paths:
        raise FileNotFoundError(f"no cellpose_tiles_index_shard* under {meta}")
    dfs: List[pd.DataFrame] = []
    for p in paths:
        if p.suffix == ".parquet":
            dfs.append(pd.read_parquet(p))
        else:
            dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)
    if "tile_id" not in df.columns:
        raise ValueError("cellpose index missing tile_id")
    n0 = len(df)
    df = df.drop_duplicates(subset=["tile_id"], keep="first").reset_index(drop=True)
    if len(df) < n0:
        LOGGER.warning("dropped %d duplicate tile_id rows", n0 - len(df))
    return df


def _sample_path(out_root: Path, split: str, class_dir: str, roi_id: str, tile_stem: str) -> Path:
    return out_root / "Graph" / "samples" / split / class_dir / roi_id / f"{tile_stem}.npz"


def _one_tile(
    row: pd.Series,
    *,
    out_root: Path,
    ang: np.ndarray,
    graph_k: int,
    patch_size: float,
    m_rho: int,
    overwrite: bool,
) -> Dict[str, Any]:
    mask_path = Path(str(row["mask_path"]))
    tile_path = Path(str(row["tile_path"]))
    split = str(row["split"])
    class_dir = str(row["class_dir"])
    roi_id = str(row["roi_id"])
    tile_stem = tile_path.stem
    patch_id = f"{split}/{class_dir}/{roi_id}/{tile_stem}"

    out_npz = _sample_path(out_root, split, class_dir, roi_id, tile_stem)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    if out_npz.exists() and not overwrite:
        # IMPORTANT: even when skipping, we must preserve split/class labels
        # so that downstream merges (roi_index_*.parquet) keep correct splits.
        try:
            cidx = class_idx_from_class_dir(class_dir)
        except Exception:
            cidx = -1
        label_7 = row.get("label_7", "")
        label_3 = row.get("label_3", "")
        return {
            "ok": True,
            "skipped": True,
            "patch_id": patch_id,
            "tile_id": str(row.get("tile_id", tile_stem)),
            "split": split,
            "class_dir": class_dir,
            "roi_id": roi_id,
            "wsi_id": str(row.get("wsi_id", "")),
            "label_7": label_7,
            "label_3": label_3,
            "class_idx": int(cidx),
            "sample_path": str(out_npz),
            "mask_path": str(mask_path),
            "tile_path": str(tile_path),
            "orig_row": int(row.get("tile_row", row.get("row", 0))),
            "orig_col": int(row.get("tile_col", row.get("col", 0))),
        }

    if not mask_path.is_file():
        return {"ok": False, "patch_id": patch_id, "error": f"mask missing: {mask_path}"}

    mask = np.load(mask_path, allow_pickle=False)
    if mask.ndim != 2:
        mask = np.squeeze(mask)
    mask = np.asarray(mask, dtype=np.int32)

    h, w = int(mask.shape[0]), int(mask.shape[1])
    labels, cx, cy = mask_centers(mask)
    if labels.size == 0:
        return {"ok": False, "patch_id": patch_id, "error": "no_foreground"}

    rho = np.stack(
        [
            ray_lengths_for_label(
                mask=mask, label_id=int(lab), cx=float(x), cy=float(y), ang=ang
            )
            for lab, x, y in zip(labels, cx, cy)
        ],
        axis=0,
    ).astype(np.float32)
    xy = np.stack([cx, cy], axis=1).astype(np.float32)
    src, dst = build_knn_edges(xy=xy, k=graph_k)
    ps = max(float(patch_size), 1.0)
    dx = (xy[dst, 0] - xy[src, 0]) / ps
    dy = (xy[dst, 1] - xy[src, 1]) / ps
    dist = np.sqrt(dx * dx + dy * dy).astype(np.float32)
    edge_feat = np.stack([dx.astype(np.float32), dy.astype(np.float32), dist], axis=1)
    areas = np.array([np.sum(mask == int(lab)) for lab in labels], dtype=np.float32)

    try:
        cidx = class_idx_from_class_dir(class_dir)
    except Exception:
        cidx = -1

    label_7 = row.get("label_7", "")
    label_3 = row.get("label_3", "")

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
        image_hw=np.array([h, w], dtype=np.int32),
        ref_patch_size=np.array(float(patch_size), dtype=np.float32),
        class_idx=np.int32(cidx),
        label_7=np.array(str(label_7)),
        label_3=np.array(str(label_3)),
    )
    return {
        "ok": True,
        "skipped": False,
        "patch_id": patch_id,
        "tile_id": str(row.get("tile_id", tile_stem)),
        "split": split,
        "class_dir": class_dir,
        "roi_id": roi_id,
        "wsi_id": str(row.get("wsi_id", "")),
        "label_7": label_7,
        "label_3": label_3,
        "class_idx": int(cidx),
        "sample_path": str(out_npz),
        "mask_path": str(mask_path),
        "tile_path": str(tile_path),
        "orig_row": int(row.get("tile_row", row.get("row", 0))),
        "orig_col": int(row.get("tile_col", row.get("col", 0))),
        "n_nodes": int(xy.shape[0]),
        "n_edges": int(src.shape[0]),
        "width": w,
        "height": h,
    }


def _log_run_id_resolved(g: Dict[str, Any], log_run_id: Optional[str]) -> str:
    return (log_run_id or os.environ.get("BRACS_BUILD_GRAPH_LOG_RUN_ID") or str(g.get("log_run_id", ""))).strip()


def _resolve_log_dir(out_root: Path, lrid: str) -> Path:
    if lrid:
        return out_root / "logs" / "build_graph_tiles" / lrid
    return out_root / "logs" / "build_graph_tiles" / "run"


def run(
    cfg_path: Path,
    *,
    shard_idx: int,
    num_shards: int,
    log_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    with cfg_path.open("r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi)
    g = raw.get("build_graph_tiles", raw)
    out_root = Path(g["out_root"]).resolve()
    lrid = _log_run_id_resolved(g, log_run_id)
    graph_k = int(g.get("graph_k", 8))
    m_rho = int(g.get("directions_2d", 36))
    patch_size = float(g.get("ref_patch_size", 1000.0))
    overwrite = bool(g.get("overwrite", False))
    max_items = g.get("max_items", None)

    log_dir = _resolve_log_dir(out_root, lrid)
    log_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.handlers.clear()
    _setup_file_log(log_dir / f"shard{shard_idx}of{num_shards}.log")

    df = _load_cellpose_index(out_root)
    df = df.sort_values("tile_path" if "tile_path" in df.columns else "mask_path").reset_index(drop=True)
    if max_items is not None:
        df = df.iloc[: int(max_items)].copy()

    shard_mask = (df.index.values % num_shards) == shard_idx
    sdf = df.loc[shard_mask].reset_index(drop=True)

    LOGGER.info(
        "build_graph_tiles shard %d/%d rows=%d (total_index=%d) out=%s",
        shard_idx, num_shards, len(sdf), len(df), out_root,
    )

    ang = angles_2d(m_rho)
    ang_path = out_root / "Graph" / "angles2d.npy"
    ang_path.parent.mkdir(parents=True, exist_ok=True)
    if shard_idx == 0 and (not ang_path.exists() or overwrite):
        np.save(ang_path, ang, allow_pickle=False)

    ok: List[Dict[str, Any]] = []
    fail: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for j, (_, row) in enumerate(sdf.iterrows(), start=1):
        r = _one_tile(
            row,
            out_root=out_root,
            ang=ang,
            graph_k=graph_k,
            patch_size=patch_size,
            m_rho=m_rho,
            overwrite=overwrite,
        )
        if r.get("ok"):
            ok.append(r)
        else:
            fail.append(r)
        if j <= 3 or j % 500 == 0 or j == len(sdf):
            LOGGER.info("progress %d/%d ok=%d fail=%d", j, len(sdf), len(ok), len(fail))

    if lrid and bool(g.get("use_meta_subdir", True)):
        meta = out_root / "meta" / "build_graph_tiles" / lrid
    else:
        meta = out_root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    full_ok = pd.DataFrame(ok)
    out_p = meta / f"graph_tiles_index_shard{shard_idx}of{num_shards}.parquet"
    try:
        full_ok.to_parquet(out_p, index=False)
        idx_path = str(out_p)
    except Exception:
        out_c = out_p.with_suffix(".csv")
        full_ok.to_csv(out_c, index=False)
        idx_path = str(out_c)

    fail_p = meta / f"graph_tiles_failures_shard{shard_idx}of{num_shards}.csv"
    pd.DataFrame(fail).to_csv(fail_p, index=False)

    elapsed = time.perf_counter() - t0
    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "n_rows": int(len(sdf)),
        "n_ok": int(len(ok)),
        "n_fail": int(len(fail)),
        "n_skipped": int(len([x for x in ok if x.get("skipped")])),
        "index_path": idx_path,
        "failures_path": str(fail_p),
        "elapsed_s": round(elapsed, 2),
    }
    (meta / f"graph_tiles_summary_shard{shard_idx}of{num_shards}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    LOGGER.info("build_graph_tiles shard done: %s", summary)
    return summary


def _setup_file_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    LOGGER.addHandler(sh)
    fh = logging.FileHandler(path, mode="a")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    LOGGER.addHandler(fh)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Build graph .npz from Cellpose tile masks")
    p.add_argument("-c", "--config", type=str, required=True)
    p.add_argument("--shard-idx", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument(
        "--log-run-id", type=str, default=None,
        help="log + meta 子目录名；等价环境变量 BRACS_BUILD_GRAPH_LOG_RUN_ID",
    )
    args = p.parse_args(argv)
    if args.log_run_id:
        os.environ["BRACS_BUILD_GRAPH_LOG_RUN_ID"] = str(args.log_run_id)
    run(
        Path(args.config),
        shard_idx=int(args.shard_idx),
        num_shards=int(args.num_shards),
        log_run_id=str(args.log_run_id) if args.log_run_id else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
