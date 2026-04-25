from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

from .io_utils import Dirs, load_config, map_project_path, setup_logging, write_json


LOGGER_NAME = "bracs.stability.tile_windows"


@dataclass
class TileCfg:
    out_root: Path
    max_image_pixels: int = 300_000_000
    png_compress_level: int = 1


def _tile_out_path(dirs: Dirs, row: Dict[str, Any]) -> Path:
    split = str(row.get("split", ""))
    class_dir = str(row.get("class_dir", ""))
    roi_id = str(row.get("roi_id", ""))
    window_id = str(row.get("window_id", ""))
    return dirs.windows_tiles / split / class_dir / roi_id / f"{window_id}.png"


def _crop_one(src_path: Path, *, r0: int, c0: int, size: int) -> np.ndarray:
    with Image.open(src_path) as im:
        im_rgb = im.convert("RGB")
        arr = np.asarray(im_rgb, dtype=np.uint8)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    r1 = r0 + int(size)
    c1 = c0 + int(size)
    if r0 < 0 or c0 < 0 or r1 > h or c1 > w:
        raise ValueError(f"crop_oob r0={r0} c0={c0} size={size} img_hw={h}x{w}")
    return arr[r0:r1, c0:c1]


def run(cfg_path: Path) -> Dict[str, Any]:
    raw = load_config(cfg_path)
    out_root = Path(raw["out_root"])
    dirs = Dirs.make(out_root)
    cfg = TileCfg(
        out_root=out_root,
        max_image_pixels=int(raw.get("max_image_pixels", 300_000_000)),
        png_compress_level=int(raw.get("png_compress_level", 1)),
    )

    log_path = dirs.logs / "tile_windows.log"
    logger = setup_logging(log_path, name=LOGGER_NAME)

    manifest_pq = dirs.meta / "windows_manifest.parquet"
    if not manifest_pq.is_file():
        raise FileNotFoundError(f"missing windows manifest: {manifest_pq} (run sample_windows first)")

    Image.MAX_IMAGE_PIXELS = int(cfg.max_image_pixels)
    df = pd.read_parquet(manifest_pq)
    req = ["window_id", "roi_id", "split", "class_dir", "src_roi_path", "row", "col", "size"]
    for c in req:
        if c not in df.columns:
            raise ValueError(f"windows manifest missing column: {c}")

    ok_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    # Speed: group by ROI source so we decode each large ROI once.
    df = df.copy()
    df["src_roi_path"] = df["src_roi_path"].astype(str)
    grouped = list(df.groupby("src_roi_path", sort=True))

    done = 0
    for src_path_raw, gdf in grouped:
        src = map_project_path(Path(str(src_path_raw))).resolve()
        try:
            if not src.is_file():
                raise FileNotFoundError(f"src_roi_missing:{src}")
            with Image.open(src) as im:
                im_rgb = im.convert("RGB")
                full = np.asarray(im_rgb, dtype=np.uint8)
            H, W = int(full.shape[0]), int(full.shape[1])
        except Exception as e:
            # Mark all windows under this ROI as failures.
            for r in gdf.to_dict(orient="records"):
                fail_rows.append(
                    {
                        "ok": False,
                        "window_id": str(r.get("window_id", "")),
                        "roi_id": str(r.get("roi_id", "")),
                        "error": str(e),
                        "src_roi_path": str(src),
                    }
                )
                done += 1
            continue

        for r in gdf.to_dict(orient="records"):
            window_id = str(r["window_id"])
            out_p = _tile_out_path(dirs, r)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                r0 = int(r["row"])
                c0 = int(r["col"])
                sz = int(r["size"])
                r1 = r0 + sz
                c1 = c0 + sz
                if r0 < 0 or c0 < 0 or r1 > H or c1 > W:
                    raise ValueError(f"crop_oob r0={r0} c0={c0} size={sz} img_hw={H}x{W}")
                tile = full[r0:r1, c0:c1]
                Image.fromarray(tile).save(
                    out_p,
                    format="PNG",
                    optimize=False,
                    compress_level=int(cfg.png_compress_level),
                )
                ok_rows.append(
                    {
                        "ok": True,
                        "window_id": window_id,
                        "roi_id": str(r["roi_id"]),
                        "split": str(r["split"]),
                        "class_dir": str(r["class_dir"]),
                        "size": int(r["size"]),
                        "row": int(r["row"]),
                        "col": int(r["col"]),
                        "src_roi_path": str(src),
                        "tile_path": str(out_p),
                    }
                )
            except Exception as e:
                fail_rows.append(
                    {
                        "ok": False,
                        "window_id": window_id,
                        "roi_id": str(r.get("roi_id", "")),
                        "error": str(e),
                        "src_roi_path": str(src),
                    }
                )
            done += 1
            if done <= 3 or done % 200 == 0 or done == len(df):
                logger.info("progress %d/%d ok=%d fail=%d", done, len(df), len(ok_rows), len(fail_rows))

    elapsed = time.perf_counter() - t0
    idx_csv = dirs.meta / "windows_tiles_index.csv"
    pd.DataFrame(ok_rows).to_csv(idx_csv, index=False)
    fail_csv = dirs.meta / "windows_tiles_failures.csv"
    pd.DataFrame(fail_rows).to_csv(fail_csv, index=False)
    summary = {
        "n_total": int(len(df)),
        "n_ok": int(len(ok_rows)),
        "n_fail": int(len(fail_rows)),
        "elapsed_s": round(float(elapsed), 3),
        "index_csv": str(idx_csv),
        "failures_csv": str(fail_csv),
        "log": str(log_path),
    }
    write_json(dirs.meta / "windows_tiles_summary.json", summary)
    logger.info("tile_windows done: %s", summary)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Crop windows PNGs from RoI sources (no padding)")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

