"""Run Cellpose on arbitrary-sized window tiles (sharded)."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from .io_utils import Dirs, load_config, map_project_path, setup_logging, write_json


LOGGER_NAME = "bracs.stability.cellpose_windows"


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


def _mask_out_path(dirs: Dirs, row: Dict[str, Any]) -> Path:
    split = str(row.get("split", ""))
    class_dir = str(row.get("class_dir", ""))
    roi_id = str(row.get("roi_id", ""))
    window_id = str(row.get("window_id", ""))
    return dirs.cellpose_masks / split / class_dir / roi_id / f"{window_id}.npy"


@dataclass
class RunConfig:
    out_root: Path
    use_gpu: bool = True
    model_type: str = "nuclei"
    pretrained_model: Optional[str] = None
    diameter: Optional[float] = None
    channels: Tuple[int, int] = (0, 0)
    num_workers: int = 8
    overwrite: bool = False


def _load_windows_index(dirs: Dirs) -> pd.DataFrame:
    idx_csv = dirs.meta / "windows_tiles_index.csv"
    if not idx_csv.is_file():
        raise FileNotFoundError(f"missing windows_tiles_index.csv: {idx_csv} (run tile_windows first)")
    df = pd.read_csv(idx_csv)
    for c in ["window_id", "roi_id", "split", "class_dir", "tile_path"]:
        if c not in df.columns:
            raise ValueError(f"windows tiles index missing column: {c}")
    return df


def run(cfg_path: Path, *, shard_idx: int, num_shards: int) -> Dict[str, Any]:
    raw = load_config(cfg_path)
    out_root = Path(raw["out_root"])
    dirs = Dirs.make(out_root)

    cp_raw = raw.get("cellpose", raw.get("cellpose_windows", {})) or {}
    cfg = RunConfig(
        out_root=out_root,
        use_gpu=bool(cp_raw.get("use_gpu", True)),
        model_type=str(cp_raw.get("model_type", "nuclei")) if cp_raw.get("model_type") is not None else "nuclei",
        pretrained_model=cp_raw.get("pretrained_model", None),
        diameter=cp_raw.get("diameter", None),
        channels=tuple(cp_raw.get("channels", [0, 0])),
        num_workers=int(cp_raw.get("num_workers", 8)),
        overwrite=bool(cp_raw.get("overwrite", False)),
    )

    log_path = dirs.logs / f"cellpose_windows_shard{int(shard_idx)}of{int(num_shards)}.log"
    logger = setup_logging(log_path, name=LOGGER_NAME)

    df = _load_windows_index(dirs)
    df = df.copy()
    df["tile_path"] = df["tile_path"].astype(str)
    df = df.sort_values("tile_path").reset_index(drop=True)
    shard_mask = (df.index.values % int(num_shards)) == int(shard_idx)
    sdf = df.loc[shard_mask].reset_index(drop=True)
    logger.info("cellpose_windows start shard=%d/%d rows=%d total=%d out=%s", shard_idx, num_shards, len(sdf), len(df), dirs.out_root)

    model = _init_cellpose_model(cfg.use_gpu, cfg.model_type, cfg.pretrained_model)
    infer_lock = threading.Lock()

    ok_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for j, r in enumerate(sdf.to_dict(orient="records"), start=1):
        tile_path = map_project_path(Path(str(r["tile_path"]))).resolve()
        out_path = _mask_out_path(dirs, r)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if out_path.exists() and (not cfg.overwrite):
                ok_rows.append({**r, "mask_path": str(out_path), "ok": True, "skipped": True})
                continue
            img = np.asarray(Image.open(tile_path).convert("RGB"), dtype=np.uint8)
            with infer_lock:
                masks = _eval_cellpose(img, model, channels=cfg.channels, diameter=cfg.diameter)
            np.save(out_path, masks, allow_pickle=False)
            ok_rows.append({**r, "mask_path": str(out_path), "ok": True, "skipped": False})
        except Exception as e:
            fail_rows.append({**r, "ok": False, "error": str(e)})

        if j <= 3 or j % 200 == 0 or j == len(sdf):
            logger.info("progress %d/%d ok=%d fail=%d", j, len(sdf), len(ok_rows), len(fail_rows))

    elapsed = time.perf_counter() - t0
    idx_pq = dirs.meta / f"cellpose_windows_index_shard{int(shard_idx)}of{int(num_shards)}.parquet"
    try:
        pd.DataFrame(ok_rows).to_parquet(idx_pq, index=False)
        idx_path = idx_pq
    except Exception:
        idx_path = idx_pq.with_suffix(".csv")
        pd.DataFrame(ok_rows).to_csv(idx_path, index=False)
    fail_csv = dirs.meta / f"cellpose_windows_failures_shard{int(shard_idx)}of{int(num_shards)}.csv"
    pd.DataFrame(fail_rows).to_csv(fail_csv, index=False)

    summary = {
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "n_total": int(len(df)),
        "n_shard": int(len(sdf)),
        "n_ok": int(len(ok_rows)),
        "n_fail": int(len(fail_rows)),
        "elapsed_s": round(float(elapsed), 3),
        "index_path": str(idx_path),
        "failures_csv": str(fail_csv),
        "log": str(log_path),
    }
    write_json(dirs.meta / f"cellpose_windows_summary_shard{int(shard_idx)}of{int(num_shards)}.json", summary)
    logger.info("cellpose_windows done: %s", json.dumps(summary, ensure_ascii=False))
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Cellpose on window tiles (sharded)")
    p.add_argument("-c", "--config", type=str, required=True)
    p.add_argument("--shard-idx", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve(), shard_idx=int(args.shard_idx), num_shards=int(args.num_shards))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

