"""Full prediction for BRACS tile graphs using elc_iso_radius_grow (raw heads).

Reads an index parquet (with at least: patch_id, sample_path, split, class_dir, roi_id).
Writes one *_pred.npz per tile under:
  <out_root>/ModelPredicates/elc_iso_radius_grow/tiles/<split>/<class_dir>/<roi_id>/<tile_stem>_pred.npz

Also writes shard index + failures under:
  <out_root>/meta/model_pred_elc_irg/<run_id>/
and logs under:
  <out_root>/logs/model_pred_elc_irg/<run_id>/.

Sharding rule: sort by sample_path, then (row_index % num_shards == shard_idx).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml

from .smoke_forward_tiles import _import_ellipsoid_mpnn, _merge_one_sample


LOGGER_NAME = "bracs.roi_preprocess.model_pred_elc_irg"


@dataclass
class PredCfg:
    out_root: Path
    index_parquet: Path
    ckpt: Path
    overwrite: bool = False
    min_nodes: int = 2
    log_run_id: str = ""


def _log_run_id_resolved(g: Dict[str, Any], log_run_id: Optional[str]) -> str:
    return (log_run_id or os.environ.get("BRACS_MODEL_PRED_RUN_ID") or str(g.get("log_run_id", ""))).strip()


def _resolve_dirs(out_root: Path, run_id: str) -> Dict[str, Path]:
    pred_root = out_root / "ModelPredicates" / "elc_iso_radius_grow" / "tiles"
    meta_dir = out_root / "meta" / "model_pred_elc_irg" / run_id
    log_dir = out_root / "logs" / "model_pred_elc_irg" / run_id
    return {"pred_root": pred_root, "meta_dir": meta_dir, "log_dir": log_dir}


def _setup_logger(log_file: Path):
    import logging

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def _tile_stem_from_patch_id(patch_id: str) -> str:
    # patch_id is "<split>/<class_dir>/<roi_id>/<tile_stem>"
    return str(patch_id).rsplit("/", 1)[-1]


def _pred_path(pred_root: Path, patch_id: str) -> Path:
    split, class_dir, roi_id, _tile = patch_id.split("/", 3)
    tile_stem = _tile_stem_from_patch_id(patch_id)
    return pred_root / split / class_dir / roi_id / f"{tile_stem}_pred.npz"


def _load_cfg(path: Path) -> PredCfg:
    with path.open("r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi)
    g = raw.get("model_pred_elc_irg", raw)
    return PredCfg(
        out_root=Path(g["out_root"]).resolve(),
        index_parquet=Path(g["index_parquet"]).resolve(),
        ckpt=Path(g["ckpt"]).resolve(),
        overwrite=bool(g.get("overwrite", False)),
        min_nodes=int(g.get("min_nodes", 2)),
        log_run_id=str(g.get("log_run_id", "") or "").strip(),
    )


def run(cfg_path: Path, *, shard_idx: int, num_shards: int, log_run_id: Optional[str] = None) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)

    # Resolve run id and dirs
    with cfg_path.open("r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi)
    g = raw.get("model_pred_elc_irg", raw)
    run_id = _log_run_id_resolved(g, log_run_id) or f"pred_{time.strftime('%Y%m%d_%H%M%S')}"
    dirs = _resolve_dirs(cfg.out_root, run_id)
    logger = _setup_logger(dirs["log_dir"] / f"shard{shard_idx}of{num_shards}.log")

    logger.info("model_pred start shard=%d/%d run_id=%s", shard_idx, num_shards, run_id)
    logger.info("index=%s ckpt=%s out_root=%s", cfg.index_parquet, cfg.ckpt, cfg.out_root)

    if not cfg.index_parquet.is_file():
        raise FileNotFoundError(f"index_parquet missing: {cfg.index_parquet}")
    if not cfg.ckpt.is_file():
        raise FileNotFoundError(f"ckpt missing: {cfg.ckpt}")

    df = pd.read_parquet(cfg.index_parquet)
    if "sample_path" not in df.columns:
        raise ValueError("index parquet missing sample_path")
    if "patch_id" not in df.columns:
        # Build_graph writes patch_id; but be defensive.
        raise ValueError("index parquet missing patch_id")
    if "n_nodes" in df.columns and cfg.min_nodes > 0:
        df = df[df["n_nodes"] >= int(cfg.min_nodes)].reset_index(drop=True)

    df = df.copy()
    df["sample_path"] = df["sample_path"].astype(str)
    df = df.sort_values("sample_path").reset_index(drop=True)

    shard_mask = (df.index.values % int(num_shards)) == int(shard_idx)
    sdf = df.loc[shard_mask].reset_index(drop=True)
    logger.info("rows shard=%d total_rows=%d shard_rows=%d", shard_idx, len(df), len(sdf))

    # Model init
    EllipsoidMPNN = _import_ellipsoid_mpnn()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(cfg.ckpt), map_location=device, weights_only=False)
    ck_cfg = ckpt.get("cfg") or {}
    zcfg = ck_cfg.get("elc_iso_radius_grow", {})
    mcfg = zcfg.get("model", {})
    directions = int(zcfg.get("directions_2d", 36))
    in_dim = directions + 2

    model = EllipsoidMPNN(
        in_dim=in_dim,
        edge_dim=3,
        hidden_dim=int(mcfg.get("hidden_dim", 128)),
        layers=int(mcfg.get("layers", 3)),
        dropout=float(mcfg.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    ok_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for j, (_, row) in enumerate(sdf.iterrows(), start=1):
        patch_id = str(row["patch_id"])
        sp = Path(str(row["sample_path"]))
        out_p = _pred_path(dirs["pred_root"], patch_id)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        if out_p.exists() and (not cfg.overwrite):
            # IMPORTANT: keep split/class metadata even when skipping so that
            # downstream analysis can rely on pred_index_all.parquet.
            try:
                split, class_dir, roi_id, _tile = patch_id.split("/", 3)
            except Exception:
                split, class_dir, roi_id = str(row.get("split", "")), str(row.get("class_dir", "")), str(row.get("roi_id", ""))
            ok_rows.append(
                {
                    "ok": True,
                    "skipped": True,
                    "patch_id": patch_id,
                    "sample_path": str(sp),
                    "pred_path": str(out_p),
                    "split": str(row.get("split", split) or split),
                    "class_dir": str(row.get("class_dir", class_dir) or class_dir),
                    "roi_id": str(row.get("roi_id", roi_id) or roi_id),
                    "n_nodes": int(row.get("n_nodes", -1)),
                    "n_edges": int(row.get("n_edges", -1)),
                }
            )
            continue

        try:
            z = np.load(sp, allow_pickle=False)
            xy = z["xy"].astype(np.float32)
            rho2d = z["rho2d"].astype(np.float32)
            if int(rho2d.shape[1]) != directions:
                raise ValueError(f"rho2d dim mismatch: {rho2d.shape[1]} vs {directions}")

            batch = _merge_one_sample(
                xy,
                rho2d,
                z["edge_src"],
                z["edge_dst"],
                z["edge_feat"],
                z["mask_area"],
                device,
            )
            with torch.no_grad():
                out = model(
                    batch["x"],
                    edge_src=batch["edge_src"],
                    edge_dst=batch["edge_dst"],
                    edge_feat=batch["edge_feat"],
                )

            # Save raw heads as float32 numpy.
            np.savez_compressed(
                out_p,
                patch_id=np.array(patch_id),
                dxdy=out["dxdy"].detach().float().cpu().numpy().astype(np.float32),
                z_cell_raw=out["z_cell_raw"].detach().float().cpu().numpy().astype(np.float32),
                z_nuc_raw=out["z_nuc_raw"].detach().float().cpu().numpy().astype(np.float32),
                diag_raw=out["diag_raw"].detach().float().cpu().numpy().astype(np.float32),
                off=out["off"].detach().float().cpu().numpy().astype(np.float32),
            )

            ok_rows.append(
                {
                    "ok": True,
                    "skipped": False,
                    "patch_id": patch_id,
                    "sample_path": str(sp),
                    "pred_path": str(out_p),
                    "split": str(row.get("split", "")),
                    "class_dir": str(row.get("class_dir", "")),
                    "roi_id": str(row.get("roi_id", "")),
                    "n_nodes": int(row.get("n_nodes", xy.shape[0])),
                    "n_edges": int(row.get("n_edges", int(z["edge_src"].shape[0]))),
                }
            )
        except Exception as e:
            fail_rows.append({"patch_id": patch_id, "sample_path": str(sp), "error": str(e)})

        if j <= 3 or j % 500 == 0 or j == len(sdf):
            logger.info("progress %d/%d ok=%d fail=%d", j, len(sdf), len(ok_rows), len(fail_rows))

    elapsed = time.perf_counter() - t0
    dirs["meta_dir"].mkdir(parents=True, exist_ok=True)
    ok_df = pd.DataFrame(ok_rows)
    fail_df = pd.DataFrame(fail_rows)

    out_idx = dirs["meta_dir"] / f"pred_index_shard{shard_idx}of{num_shards}.parquet"
    try:
        ok_df.to_parquet(out_idx, index=False)
        idx_path = out_idx
    except Exception:
        out_csv = out_idx.with_suffix(".csv")
        ok_df.to_csv(out_csv, index=False)
        idx_path = out_csv

    fail_path = dirs["meta_dir"] / f"pred_failures_shard{shard_idx}of{num_shards}.csv"
    fail_df.to_csv(fail_path, index=False)

    summary = {
        "run_id": run_id,
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "n_total_rows": int(len(df)),
        "n_shard_rows": int(len(sdf)),
        "n_ok": int((ok_df["ok"] == True).sum()) if "ok" in ok_df.columns else int(len(ok_df)),
        "n_fail": int(len(fail_df)),
        "elapsed_s": round(elapsed, 3),
        "index_path": str(idx_path),
        "failures_path": str(fail_path),
        "pred_root": str(dirs["pred_root"]),
        "device": str(device),
        "ckpt_path": str(cfg.ckpt),
        "checkpoint_epoch": ckpt.get("epoch"),
        "model_in_dim": int(in_dim),
    }
    (dirs["meta_dir"] / f"pred_summary_shard{shard_idx}of{num_shards}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("model_pred done shard=%d/%d ok=%d fail=%d elapsed=%.1fs", shard_idx, num_shards, summary["n_ok"], summary["n_fail"], elapsed)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="BRACS tile raw-head prediction (elc_iso_radius_grow)")
    p.add_argument("-c", "--config", type=str, required=True)
    p.add_argument("--shard-idx", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--log-run-id", type=str, default="")
    args = p.parse_args(argv)
    if args.log_run_id:
        os.environ["BRACS_MODEL_PRED_RUN_ID"] = str(args.log_run_id)
    run(Path(args.config), shard_idx=int(args.shard_idx), num_shards=int(args.num_shards), log_run_id=str(args.log_run_id) if args.log_run_id else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

