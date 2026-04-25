"""Tile each routed RoI into 1000x1000 physical PNG patches.

Output layout:
  <output_root>/RoI_patches_1000/<split>/<class_dir>/<roi_id>/<roi_id>__r<r>_c<c>.png

Tiling rules:
  - dim >= tile_size: use ceil(dim/tile_size) tiles, with start positions spread to
    align to the boundary; for n>=2 the first tile starts at 0 and the last at
    dim-tile_size, middle ones evenly spaced (may have small overlap, no padding).
  - dim <  tile_size: a single tile at 0, padded on the right / bottom with
    ``pad_value`` up to tile_size.
  - tissue filter: a tile is kept iff (1 - white_ratio) >= tissue_threshold, where
    white_ratio = fraction of pixels whose R,G,B all >= white_cutoff.

Manifest columns (one row per KEPT tile):
  tile_id, roi_id, split, class_dir, label_7, label_3, wsi_id,
  orig_width, orig_height, row, col, pad_h, pad_w, tissue_ratio,
  src_roi_path, tile_path
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image


LOGGER = logging.getLogger("bracs.organize_dataset.tile_roi")

TILE_MANIFEST_COLS = [
    "tile_id", "roi_id", "split", "class_dir", "label_7", "label_3", "wsi_id",
    "orig_width", "orig_height", "row", "col", "pad_h", "pad_w", "tissue_ratio",
    "src_roi_path", "tile_path",
]


@dataclass
class TileConfig:
    tile_size: int = 1000
    tissue_threshold: float = 0.3
    white_cutoff: int = 220
    pad_value: int = 255
    max_image_pixels: int = 300_000_000
    num_workers: int = 8


def _compute_starts(dim: int, tile: int) -> List[int]:
    """Return 0-indexed starting coordinates for tiles along one axis."""
    if dim <= 0:
        return []
    if dim <= tile:
        return [0]  # pad
    n = math.ceil(dim / tile)
    if n == 1:
        return [0]
    span = dim - tile
    starts = [int(round(i * span / (n - 1))) for i in range(n)]
    # deduplicate while preserving order
    seen = set()
    out = []
    for s in starts:
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out


def _extract_tile(
    img_arr: np.ndarray, row: int, col: int, tile_size: int, pad_value: int
) -> Tuple[np.ndarray, int, int]:
    """Crop a tile starting at (row, col). Pad with pad_value if needed."""
    h, w = img_arr.shape[:2]
    r0 = max(0, min(row, h))
    c0 = max(0, min(col, w))
    r1 = min(r0 + tile_size, h)
    c1 = min(c0 + tile_size, w)
    crop = img_arr[r0:r1, c0:c1]

    pad_h = tile_size - (r1 - r0)
    pad_w = tile_size - (c1 - c0)
    if pad_h > 0 or pad_w > 0:
        ch = img_arr.shape[2] if img_arr.ndim == 3 else 1
        shape = (tile_size, tile_size, ch) if img_arr.ndim == 3 else (tile_size, tile_size)
        tile = np.full(shape, pad_value, dtype=img_arr.dtype)
        tile[: (r1 - r0), : (c1 - c0)] = crop
    else:
        tile = crop
    return tile, pad_h, pad_w


def _tissue_ratio(tile: np.ndarray, white_cutoff: int) -> float:
    if tile.ndim == 3:
        is_white = np.all(tile >= white_cutoff, axis=2)
    else:
        is_white = tile >= white_cutoff
    return float(1.0 - is_white.mean())


def _process_one(args: Dict[str, Any]) -> Dict[str, Any]:
    cfg: TileConfig = args["cfg"]
    roi_row: Dict[str, Any] = args["row"]
    out_root: Path = Path(args["out_root"])

    # Allow decompression of very large PNG files (RoIs reach ~170 MP).
    Image.MAX_IMAGE_PIXELS = int(cfg.max_image_pixels)

    src_path = Path(roi_row["src_path"])
    split = str(roi_row["split_new"])
    class_dir = str(roi_row["class_dir"])
    roi_id = str(roi_row["roi_id"])

    tile_dir = out_root / "RoI_patches_1000" / split / class_dir / roi_id
    tile_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    try:
        with Image.open(src_path) as im:
            im_rgb = im.convert("RGB")
            img_arr = np.asarray(im_rgb, dtype=np.uint8)
    except Exception as e:
        return {
            "ok": False, "roi_id": roi_id, "error": f"read_fail:{e}",
            "src_roi_path": str(src_path), "kept": [], "dropped": [],
            "elapsed_s": time.perf_counter() - t0,
        }

    h, w = int(img_arr.shape[0]), int(img_arr.shape[1])
    rows = _compute_starts(h, cfg.tile_size)
    cols = _compute_starts(w, cfg.tile_size)

    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []

    for r in rows:
        for c in cols:
            tile, pad_h, pad_w = _extract_tile(img_arr, r, c, cfg.tile_size, cfg.pad_value)
            tr = _tissue_ratio(tile, cfg.white_cutoff)
            tile_name = f"{roi_id}__r{r:05d}_c{c:05d}.png"
            tile_id = f"{roi_id}__r{r:05d}_c{c:05d}"
            tile_path = tile_dir / tile_name
            rec = {
                "tile_id": tile_id,
                "roi_id": roi_id,
                "split": split,
                "class_dir": class_dir,
                "label_7": roi_row.get("label_7"),
                "label_3": roi_row.get("label_3"),
                "wsi_id": roi_row.get("wsi_id"),
                "orig_width": w,
                "orig_height": h,
                "row": r,
                "col": c,
                "pad_h": pad_h,
                "pad_w": pad_w,
                "tissue_ratio": round(float(tr), 6),
                "src_roi_path": str(src_path),
                "tile_path": str(tile_path),
            }
            if tr < cfg.tissue_threshold:
                dropped.append(rec)
                continue
            if not tile_path.exists():
                Image.fromarray(tile).save(tile_path, format="PNG", optimize=False, compress_level=1)
            kept.append(rec)

    return {
        "ok": True,
        "roi_id": roi_id,
        "orig_hw": (h, w),
        "n_kept": len(kept),
        "n_dropped": len(dropped),
        "kept": kept,
        "dropped": dropped,
        "src_roi_path": str(src_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _load_roi_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"roi_manifest not found: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fi:
        r = csv.DictReader(fi)
        for row in r:
            rows.append(dict(row))
    return rows


def run(cfg_path: Path) -> Dict[str, Any]:
    with cfg_path.open("r", encoding="utf-8") as fi:
        cfg_all = yaml.safe_load(fi)
    out_root = Path(cfg_all["output_root"]).resolve()
    tcfg_raw = cfg_all.get("tile", {})
    tcfg = TileConfig(
        tile_size=int(tcfg_raw.get("tile_size", 1000)),
        tissue_threshold=float(tcfg_raw.get("tissue_threshold", 0.3)),
        white_cutoff=int(tcfg_raw.get("white_cutoff", 220)),
        pad_value=int(tcfg_raw.get("pad_value", 255)),
        max_image_pixels=int(tcfg_raw.get("max_image_pixels", 300_000_000)),
        num_workers=int(tcfg_raw.get("num_workers", 8)),
    )

    manifest_path = out_root / "meta" / "roi_manifest.csv"
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.setLevel(logging.INFO)
    if not LOGGER.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        sh = logging.StreamHandler(); sh.setFormatter(fmt); LOGGER.addHandler(sh)
        fh = logging.FileHandler(logs_dir / "tile_roi.log", mode="a"); fh.setFormatter(fmt); LOGGER.addHandler(fh)

    LOGGER.info(
        "tile_roi start; out_root=%s tile_size=%d tissue_threshold=%.2f num_workers=%d",
        out_root, tcfg.tile_size, tcfg.tissue_threshold, tcfg.num_workers,
    )

    roi_rows = _load_roi_manifest(manifest_path)
    LOGGER.info("loaded %d routed RoI rows from %s", len(roi_rows), manifest_path)

    # Prepare args for the worker pool
    tasks = [{"cfg": tcfg, "row": row, "out_root": str(out_root)} for row in roi_rows]

    patch_dir_root = out_root / "RoI_patches_1000"
    patch_dir_root.mkdir(parents=True, exist_ok=True)

    kept_rows: List[Dict[str, Any]] = []
    dropped_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    if tcfg.num_workers <= 1:
        for i, t in enumerate(tasks):
            res = _process_one(t)
            if not res["ok"]:
                fail_rows.append(res)
                LOGGER.error("FAIL roi=%s err=%s", res["roi_id"], res.get("error", ""))
                continue
            kept_rows.extend(res["kept"])
            dropped_rows.extend(res["dropped"])
            if i < 5 or (i + 1) % 200 == 0:
                LOGGER.info(
                    "roi %d/%d id=%s hw=%s kept=%d dropped=%d %.2fs",
                    i + 1, len(tasks), res["roi_id"], res.get("orig_hw"),
                    res["n_kept"], res["n_dropped"], res["elapsed_s"],
                )
    else:
        with ProcessPoolExecutor(max_workers=tcfg.num_workers) as ex:
            futures = {ex.submit(_process_one, t): i for i, t in enumerate(tasks)}
            done_count = 0
            for fut in as_completed(futures):
                done_count += 1
                res = fut.result()
                if not res["ok"]:
                    fail_rows.append(res)
                    LOGGER.error("FAIL roi=%s err=%s", res["roi_id"], res.get("error", ""))
                    continue
                kept_rows.extend(res["kept"])
                dropped_rows.extend(res["dropped"])
                if done_count < 5 or done_count % 200 == 0 or done_count == len(tasks):
                    LOGGER.info(
                        "progress %d/%d last_roi=%s kept=%d dropped=%d",
                        done_count, len(tasks), res["roi_id"], res["n_kept"], res["n_dropped"],
                    )

    elapsed = time.perf_counter() - t0
    LOGGER.info(
        "tile_roi done: roi=%d tiles_kept=%d tiles_dropped=%d fail=%d elapsed=%.1fs",
        len(tasks), len(kept_rows), len(dropped_rows), len(fail_rows), elapsed,
    )

    meta_dir = out_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    def _write_csv(rows: List[Dict[str, Any]], path: Path, cols: List[str]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    _write_csv(kept_rows, meta_dir / "roi_patches_manifest.csv", TILE_MANIFEST_COLS)
    _write_csv(dropped_rows, meta_dir / "roi_patches_dropped.csv", TILE_MANIFEST_COLS + [])
    _write_csv(
        fail_rows,
        meta_dir / "roi_patches_failures.csv",
        ["roi_id", "error", "src_roi_path", "elapsed_s"],
    )

    # Per-split / per-class tile counts
    by_split_class: Dict[str, Dict[str, int]] = {}
    per_roi_counts: Dict[str, int] = {}
    for r in kept_rows:
        by_split_class.setdefault(r["split"], {}).setdefault(r["class_dir"], 0)
        by_split_class[r["split"]][r["class_dir"]] += 1
        per_roi_counts[r["roi_id"]] = per_roi_counts.get(r["roi_id"], 0) + 1

    summary = {
        "tile_size": tcfg.tile_size,
        "tissue_threshold": tcfg.tissue_threshold,
        "n_roi_processed": len(tasks),
        "n_roi_failed": len(fail_rows),
        "n_tiles_kept": len(kept_rows),
        "n_tiles_dropped": len(dropped_rows),
        "by_new_split_class": by_split_class,
        "tiles_per_roi_stats": {
            "min": min(per_roi_counts.values()) if per_roi_counts else 0,
            "max": max(per_roi_counts.values()) if per_roi_counts else 0,
            "mean": (sum(per_roi_counts.values()) / len(per_roi_counts)) if per_roi_counts else 0.0,
        },
        "elapsed_s": round(elapsed, 2),
        "roi_patches_root": str(patch_dir_root),
    }
    (meta_dir / "roi_patches_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    LOGGER.info("tile_roi summary written to %s", meta_dir / "roi_patches_summary.json")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Tile BRACS RoI into 1000x1000 physical patches")
    p.add_argument("--config", "-c", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
