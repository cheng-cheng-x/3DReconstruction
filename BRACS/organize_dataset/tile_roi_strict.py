"""Strict non-overlapping RoI tiler (no filtering).

Tiling rules:
  - Tile size: ``tile_size`` x ``tile_size`` (default 1000).
  - Strict non-overlap, top-left anchored:
        starts along each axis = [0, tile, 2*tile, ..., (n-1)*tile]
        where n = ceil(dim / tile_size).
  - The last tile is padded on the right / bottom with ``pad_value`` so that
    every output PNG is exactly ``tile_size`` x ``tile_size``.
  - No tissue / white-ratio filtering: every tile is written to disk.

Output layout (a NEW subfolder under output_root, separate from the lenient
variant produced by ``tile_roi.py``):
  <output_root>/RoI_patches_1000_strict/<split>/<class_dir>/<roi_id>/
      <roi_id>__r<r>_c<c>.png
  where (r, c) are the pixel coordinates of the tile's top-left corner in the
  ORIGINAL RoI image (zero-padded to 5 digits, so sort order is meaningful).

Manifest:
  meta/roi_patches_strict_manifest.csv  -- one row per tile (all kept)
  meta/roi_patches_strict_failures.csv  -- RoIs that failed to decode
  meta/roi_patches_strict_summary.json  -- counts & stats
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image


LOGGER = logging.getLogger("bracs.organize_dataset.tile_roi_strict")

TILE_MANIFEST_COLS = [
    "tile_id", "roi_id", "split", "class_dir", "label_7", "label_3", "wsi_id",
    "orig_width", "orig_height", "row", "col", "pad_h", "pad_w",
    "src_roi_path", "tile_path",
]


@dataclass
class StrictTileConfig:
    tile_size: int = 1000
    pad_value: int = 255
    max_image_pixels: int = 300_000_000
    num_workers: int = 16
    patches_dirname: str = "RoI_patches_1000_strict"


def _strict_starts(dim: int, tile: int) -> List[int]:
    """Non-overlapping, top-left anchored starts.

    Every start is a multiple of ``tile``; the last tile may extend past ``dim``
    and gets padded by the caller.
    """
    if dim <= 0:
        return []
    n = max(1, math.ceil(dim / tile))
    return [i * tile for i in range(n)]


def _extract_tile(
    img_arr: np.ndarray, row: int, col: int, tile_size: int, pad_value: int
) -> Tuple[np.ndarray, int, int]:
    h, w = img_arr.shape[:2]
    r0, c0 = row, col
    r1 = min(r0 + tile_size, h)
    c1 = min(c0 + tile_size, w)
    crop = img_arr[r0:r1, c0:c1]

    pad_h = tile_size - (r1 - r0)
    pad_w = tile_size - (c1 - c0)
    if pad_h > 0 or pad_w > 0:
        if img_arr.ndim == 3:
            shape = (tile_size, tile_size, img_arr.shape[2])
        else:
            shape = (tile_size, tile_size)
        tile = np.full(shape, pad_value, dtype=img_arr.dtype)
        tile[: (r1 - r0), : (c1 - c0)] = crop
    else:
        tile = crop
    return tile, pad_h, pad_w


def _process_one(args: Dict[str, Any]) -> Dict[str, Any]:
    cfg: StrictTileConfig = args["cfg"]
    roi_row: Dict[str, Any] = args["row"]
    out_root: Path = Path(args["out_root"])

    Image.MAX_IMAGE_PIXELS = int(cfg.max_image_pixels)

    src_path = Path(roi_row["src_path"])
    split = str(roi_row["split_new"])
    class_dir = str(roi_row["class_dir"])
    roi_id = str(roi_row["roi_id"])

    tile_dir = out_root / cfg.patches_dirname / split / class_dir / roi_id
    tile_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    try:
        with Image.open(src_path) as im:
            im_rgb = im.convert("RGB")
            img_arr = np.asarray(im_rgb, dtype=np.uint8)
    except Exception as e:
        return {
            "ok": False, "roi_id": roi_id, "error": f"read_fail:{e}",
            "src_roi_path": str(src_path), "tiles": [],
            "elapsed_s": time.perf_counter() - t0,
        }

    h, w = int(img_arr.shape[0]), int(img_arr.shape[1])
    rows = _strict_starts(h, cfg.tile_size)
    cols = _strict_starts(w, cfg.tile_size)

    tiles: List[Dict[str, Any]] = []
    for r in rows:
        for c in cols:
            tile, pad_h, pad_w = _extract_tile(img_arr, r, c, cfg.tile_size, cfg.pad_value)
            tile_name = f"{roi_id}__r{r:05d}_c{c:05d}.png"
            tile_id = f"{roi_id}__r{r:05d}_c{c:05d}"
            tile_path = tile_dir / tile_name
            if not tile_path.exists():
                Image.fromarray(tile).save(
                    tile_path, format="PNG", optimize=False, compress_level=1
                )
            tiles.append({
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
                "src_roi_path": str(src_path),
                "tile_path": str(tile_path),
            })

    return {
        "ok": True,
        "roi_id": roi_id,
        "orig_hw": (h, w),
        "n_tiles": len(tiles),
        "tiles": tiles,
        "src_roi_path": str(src_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _load_roi_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"roi_manifest not found: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fi:
        for row in csv.DictReader(fi):
            rows.append(dict(row))
    return rows


def run(cfg_path: Path) -> Dict[str, Any]:
    with cfg_path.open("r", encoding="utf-8") as fi:
        cfg_all = yaml.safe_load(fi)
    out_root = Path(cfg_all["output_root"]).resolve()

    tcfg_raw = cfg_all.get("tile_strict", {}) or {}
    tcfg = StrictTileConfig(
        tile_size=int(tcfg_raw.get("tile_size", 1000)),
        pad_value=int(tcfg_raw.get("pad_value", 255)),
        max_image_pixels=int(tcfg_raw.get("max_image_pixels", 300_000_000)),
        num_workers=int(tcfg_raw.get("num_workers", 16)),
        patches_dirname=str(tcfg_raw.get("patches_dirname", "RoI_patches_1000_strict")),
    )

    manifest_path = out_root / "meta" / "roi_manifest.csv"
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.setLevel(logging.INFO)
    if not LOGGER.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        sh = logging.StreamHandler(); sh.setFormatter(fmt); LOGGER.addHandler(sh)
        fh = logging.FileHandler(logs_dir / "tile_roi_strict.log", mode="a")
        fh.setFormatter(fmt); LOGGER.addHandler(fh)

    LOGGER.info(
        "tile_roi_strict start; out=%s/%s tile_size=%d num_workers=%d",
        out_root, tcfg.patches_dirname, tcfg.tile_size, tcfg.num_workers,
    )

    roi_rows = _load_roi_manifest(manifest_path)
    LOGGER.info("loaded %d routed RoI rows from %s", len(roi_rows), manifest_path)

    tasks = [{"cfg": tcfg, "row": row, "out_root": str(out_root)} for row in roi_rows]
    (out_root / tcfg.patches_dirname).mkdir(parents=True, exist_ok=True)

    kept_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    if tcfg.num_workers <= 1:
        for i, t in enumerate(tasks):
            res = _process_one(t)
            if not res["ok"]:
                fail_rows.append(res)
                LOGGER.error("FAIL roi=%s err=%s", res["roi_id"], res.get("error", ""))
                continue
            kept_rows.extend(res["tiles"])
            if i < 5 or (i + 1) % 200 == 0:
                LOGGER.info(
                    "roi %d/%d id=%s hw=%s tiles=%d %.2fs",
                    i + 1, len(tasks), res["roi_id"], res.get("orig_hw"),
                    res["n_tiles"], res["elapsed_s"],
                )
    else:
        with ProcessPoolExecutor(max_workers=tcfg.num_workers) as ex:
            futures = {ex.submit(_process_one, t): i for i, t in enumerate(tasks)}
            done = 0
            for fut in as_completed(futures):
                done += 1
                res = fut.result()
                if not res["ok"]:
                    fail_rows.append(res)
                    LOGGER.error("FAIL roi=%s err=%s", res["roi_id"], res.get("error", ""))
                    continue
                kept_rows.extend(res["tiles"])
                if done < 5 or done % 200 == 0 or done == len(tasks):
                    LOGGER.info(
                        "progress %d/%d last_roi=%s tiles=%d",
                        done, len(tasks), res["roi_id"], res["n_tiles"],
                    )

    elapsed = time.perf_counter() - t0
    LOGGER.info(
        "tile_roi_strict done: roi=%d tiles=%d fail=%d elapsed=%.1fs",
        len(tasks), len(kept_rows), len(fail_rows), elapsed,
    )

    meta_dir = out_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    def _write_csv(rows: List[Dict[str, Any]], path: Path, cols: List[str]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fo:
            w = csv.DictWriter(fo, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    _write_csv(kept_rows, meta_dir / "roi_patches_strict_manifest.csv", TILE_MANIFEST_COLS)
    _write_csv(
        fail_rows,
        meta_dir / "roi_patches_strict_failures.csv",
        ["roi_id", "error", "src_roi_path", "elapsed_s"],
    )

    by_split_class: Dict[str, Dict[str, int]] = {}
    per_roi_counts: Dict[str, int] = {}
    for r in kept_rows:
        by_split_class.setdefault(r["split"], {}).setdefault(r["class_dir"], 0)
        by_split_class[r["split"]][r["class_dir"]] += 1
        per_roi_counts[r["roi_id"]] = per_roi_counts.get(r["roi_id"], 0) + 1

    summary = {
        "strategy": "strict_nonoverlap_topleft_padded_nofilter",
        "tile_size": tcfg.tile_size,
        "pad_value": tcfg.pad_value,
        "patches_dirname": tcfg.patches_dirname,
        "n_roi_processed": len(tasks),
        "n_roi_failed": len(fail_rows),
        "n_tiles": len(kept_rows),
        "by_new_split_class": by_split_class,
        "tiles_per_roi_stats": {
            "min": min(per_roi_counts.values()) if per_roi_counts else 0,
            "max": max(per_roi_counts.values()) if per_roi_counts else 0,
            "mean": (sum(per_roi_counts.values()) / len(per_roi_counts)) if per_roi_counts else 0.0,
        },
        "elapsed_s": round(elapsed, 2),
        "roi_patches_root": str(out_root / tcfg.patches_dirname),
    }
    (meta_dir / "roi_patches_strict_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    LOGGER.info("strict summary -> %s", meta_dir / "roi_patches_strict_summary.json")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Strict non-overlap RoI tiler (no filter)")
    p.add_argument("--config", "-c", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
