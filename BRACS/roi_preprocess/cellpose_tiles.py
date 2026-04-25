"""Run Cellpose on BRACS 1000x1000 strict RoI tiles.

Input:
  Organized_v1/meta/roi_patches_strict_manifest.csv
    columns include: tile_id, split, class_dir, roi_id, orig_width, orig_height,
    row, col, pad_h, pad_w, src_roi_path, tile_path

Output (under out_root):
  Cellpose/masks_npy/<split>/<class_dir>/<roi_id>/<tile_stem>.npy
  meta/cellpose_tiles_index_shard{shard_idx}of{num_shards}.parquet (or .csv fallback)
  meta/cellpose_tiles_failures_shard{...}.csv
  logs/cellpose_tiles_shard{...}.log

Sharding:
  Deterministic by sorting tile_path and taking (idx % num_shards == shard_idx).
  This is designed for multi-process / multi-GPU parallelism.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image


LOGGER = logging.getLogger("bracs.roi_preprocess.cellpose_tiles")


def _init_cellpose_model(use_gpu: bool, model_type: Optional[str], pretrained_model: Optional[str]):
    from cellpose import models  # type: ignore

    if hasattr(models, "Cellpose"):
        mt = model_type if model_type is not None else "nuclei"
        return models.Cellpose(model_type=mt, gpu=use_gpu)
    if hasattr(models, "CellposeModel"):
        kwargs: Dict[str, Any] = {"gpu": use_gpu}
        if model_type is not None:
            kwargs["model_type"] = model_type
        if pretrained_model is not None:
            kwargs["pretrained_model"] = pretrained_model
        try:
            return models.CellposeModel(**kwargs)
        except TypeError:
            return models.CellposeModel(gpu=use_gpu)
    raise RuntimeError("unsupported Cellpose API")


def _eval_cellpose(image_rgb: np.ndarray, model, *, channels: Tuple[int, int], diameter: Optional[float]) -> np.ndarray:
    out = model.eval(image_rgb, channels=list(channels), diameter=diameter)
    if isinstance(out, (tuple, list)):
        masks = out[0]
    else:
        masks = out
    masks = np.asarray(masks)
    if masks.ndim > 2:
        masks = np.squeeze(masks)
    if masks.ndim != 2:
        raise RuntimeError(f"unexpected mask ndim={masks.ndim}")
    return masks.astype(np.int32, copy=False)


def _mask_centers_and_areas(masks: np.ndarray) -> Tuple[int, float]:
    """Return (n_instances, mean_area). Lightweight QC only."""
    if masks.ndim != 2 or masks.size == 0:
        return 0, 0.0
    labels = masks.reshape(-1).astype(np.int64, copy=False)
    max_label = int(labels.max()) if labels.size else 0
    if max_label <= 0:
        return 0, 0.0
    counts = np.bincount(labels, minlength=max_label + 1)
    inst = counts[1:][counts[1:] > 0]
    if inst.size == 0:
        return 0, 0.0
    return int(inst.size), float(inst.mean())


@dataclass
class RunConfig:
    organized_root: Path
    tiles_manifest_csv: Path
    out_root: Path
    use_gpu: bool = True
    model_type: str = "nuclei"
    pretrained_model: Optional[str] = None
    diameter: Optional[float] = None
    channels: Tuple[int, int] = (0, 0)
    num_workers: int = 8
    overwrite: bool = False
    max_items: Optional[int] = None


def _setup_logging(log_path: Path) -> None:
    LOGGER.setLevel(logging.INFO)
    if LOGGER.handlers:
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    LOGGER.addHandler(sh)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path, mode="a")
    fh.setFormatter(fmt)
    LOGGER.addHandler(fh)


def _load_manifest(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"tiles manifest not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "tile_path" not in df.columns:
        raise ValueError(f"missing tile_path in manifest: {csv_path}")
    return df


def _mask_out_path(out_root: Path, split: str, class_dir: str, roi_id: str, tile_stem: str) -> Path:
    return out_root / "Cellpose" / "masks_npy" / split / class_dir / roi_id / f"{tile_stem}.npy"


def _infer_one(
    row: pd.Series,
    idx: int,
    total: int,
    *,
    model,
    infer_lock: threading.Lock,
    cfg: RunConfig,
) -> Dict[str, Any]:
    tile_path = Path(str(row["tile_path"]))
    split = str(row["split"])
    class_dir = str(row["class_dir"])
    roi_id = str(row["roi_id"])
    tile_stem = tile_path.stem

    out_path = _mask_out_path(cfg.out_root, split, class_dir, roi_id, tile_stem)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and (not cfg.overwrite):
        return {
            "ok": True,
            "skipped": True,
            "idx": idx,
            "total": total,
            "tile_id": str(row.get("tile_id", tile_stem)),
            "tile_path": str(tile_path),
            "mask_path": str(out_path),
            "split": split,
            "class_dir": class_dir,
            "roi_id": roi_id,
            "read_s": 0.0,
            "infer_s": 0.0,
            "n_instances": int(row.get("n_instances", 0) or 0),
            "mean_area": float(row.get("mean_area", 0.0) or 0.0),
        }

    t0 = time.perf_counter()
    try:
        s = time.perf_counter()
        img = np.asarray(Image.open(tile_path).convert("RGB"), dtype=np.uint8)
        read_s = time.perf_counter() - s

        s = time.perf_counter()
        with infer_lock:
            masks = _eval_cellpose(img, model, channels=cfg.channels, diameter=cfg.diameter)
        infer_s = time.perf_counter() - s

        np.save(out_path, masks, allow_pickle=False)
        n_inst, mean_area = _mask_centers_and_areas(masks)

        return {
            "ok": True,
            "skipped": False,
            "idx": idx,
            "total": total,
            "tile_id": str(row.get("tile_id", tile_stem)),
            "tile_path": str(tile_path),
            "mask_path": str(out_path),
            "split": split,
            "class_dir": class_dir,
            "roi_id": roi_id,
            "tile_row": int(row.get("row", 0)),
            "tile_col": int(row.get("col", 0)),
            "pad_h": int(row.get("pad_h", 0)),
            "pad_w": int(row.get("pad_w", 0)),
            "read_s": round(read_s, 6),
            "infer_s": round(infer_s, 6),
            "total_s": round(time.perf_counter() - t0, 6),
            "n_instances": int(n_inst),
            "mean_area": float(mean_area),
            "width": int(1000),
            "height": int(1000),
        }
    except Exception as e:
        return {
            "ok": False,
            "idx": idx,
            "total": total,
            "tile_id": str(row.get("tile_id", tile_stem)),
            "tile_path": str(tile_path),
            "split": split,
            "class_dir": class_dir,
            "roi_id": roi_id,
            "error": str(e),
            "total_s": round(time.perf_counter() - t0, 6),
        }


def _write_df_parquet_or_csv(df: pd.DataFrame, parquet_path: Path) -> Path:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception:
        csv_path = parquet_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path


def run(
    cfg: RunConfig,
    *,
    shard_idx: int,
    num_shards: int,
) -> Dict[str, Any]:
    out_logs = cfg.out_root / "logs"
    _setup_logging(out_logs / f"cellpose_tiles_shard{shard_idx}of{num_shards}.log")

    tiles_csv = cfg.organized_root / cfg.tiles_manifest_csv
    df = _load_manifest(tiles_csv)
    df = df.copy()
    df["tile_path"] = df["tile_path"].astype(str)
    df = df.sort_values("tile_path").reset_index(drop=True)

    if cfg.max_items is not None:
        df = df.iloc[: int(cfg.max_items)].copy()

    if num_shards <= 0:
        raise ValueError("num_shards must be >= 1")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must be in [0, {num_shards-1}]")

    shard_mask = (df.index.values % num_shards) == shard_idx
    sdf = df.loc[shard_mask].reset_index(drop=True)

    LOGGER.info(
        "cellpose_tiles start shard=%d/%d tiles=%d (all=%d) out=%s",
        shard_idx, num_shards, len(sdf), len(df), cfg.out_root,
    )

    model = _init_cellpose_model(cfg.use_gpu, cfg.model_type, cfg.pretrained_model)
    infer_lock = threading.Lock()

    ok_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    total = len(sdf)
    # Keep GPU inference single-threaded, but overlap IO/post by worker threads.
    max_workers = max(1, int(cfg.num_workers))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {}
        submit_i = 0
        # small queue so we don't load too many images at once
        queue_cap = max(8, 2 * max_workers)

        def _submit(i: int) -> None:
            row = sdf.iloc[i]
            fut = ex.submit(_infer_one, row, i + 1, total, model=model, infer_lock=infer_lock, cfg=cfg)
            futures[fut] = i

        while submit_i < total and len(futures) < queue_cap:
            _submit(submit_i)
            submit_i += 1

        done_count = 0
        while futures:
            done, _ = wait(futures.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                futures.pop(fut, None)
                res = fut.result()
                done_count += 1
                if res.get("ok"):
                    ok_rows.append(res)
                else:
                    fail_rows.append(res)
                    LOGGER.error("FAIL %s", json.dumps(res, ensure_ascii=False))
                if done_count <= 3 or done_count % 500 == 0 or done_count == total:
                    LOGGER.info(
                        "progress %d/%d ok=%d fail=%d",
                        done_count, total, len(ok_rows), len(fail_rows),
                    )
            while submit_i < total and len(futures) < queue_cap:
                _submit(submit_i)
                submit_i += 1

    elapsed = time.perf_counter() - t0
    LOGGER.info("cellpose_tiles done shard=%d/%d ok=%d fail=%d elapsed=%.1fs", shard_idx, num_shards, len(ok_rows), len(fail_rows), elapsed)

    meta_dir = cfg.out_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    ok_df = pd.DataFrame(ok_rows)
    fail_df = pd.DataFrame(fail_rows)
    idx_path = _write_df_parquet_or_csv(
        ok_df,
        meta_dir / f"cellpose_tiles_index_shard{shard_idx}of{num_shards}.parquet",
    )
    fail_path = meta_dir / f"cellpose_tiles_failures_shard{shard_idx}of{num_shards}.csv"
    fail_df.to_csv(fail_path, index=False)

    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "n_tiles_total": int(len(df)),
        "n_tiles_shard": int(total),
        "n_ok": int(len(ok_rows)),
        "n_fail": int(len(fail_rows)),
        "elapsed_s": round(elapsed, 2),
        "index_path": str(idx_path),
        "failures_path": str(fail_path),
        "masks_root": str(cfg.out_root / "Cellpose" / "masks_npy"),
    }
    (meta_dir / f"cellpose_tiles_summary_shard{shard_idx}of{num_shards}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def load_config(path: Path) -> RunConfig:
    import yaml

    with path.open("r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi)
    r = raw.get("cellpose_tiles", raw)

    return RunConfig(
        organized_root=Path(r["organized_root"]),
        tiles_manifest_csv=Path(r.get("tiles_manifest_csv", "meta/roi_patches_strict_manifest.csv")),
        out_root=Path(r["out_root"]),
        use_gpu=bool(r.get("use_gpu", True)),
        model_type=str(r.get("model_type", "nuclei")) if r.get("model_type") is not None else "nuclei",
        pretrained_model=r.get("pretrained_model", None),
        diameter=r.get("diameter", None),
        channels=tuple(r.get("channels", [0, 0])),
        num_workers=int(r.get("num_workers", 8)),
        overwrite=bool(r.get("overwrite", False)),
        max_items=r.get("max_items", None),
    )


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Cellpose on BRACS 1000x1000 strict tiles (sharded)")
    p.add_argument("--config", "-c", type=str, required=True)
    p.add_argument("--shard-idx", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    args = p.parse_args(argv)

    cfg = load_config(Path(args.config))
    run(cfg, shard_idx=int(args.shard_idx), num_shards=int(args.num_shards))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

