"""Run raw-head predicate prediction on window graph samples.

Minimal adaptation of `Code/BRACS/roi_preprocess/predict_tiles_raw.py`.

Input index parquet must contain at least:
- window_id (used as patch_id)
- sample_path (graph sample .npz path)
- split, class_dir, roi_id

Outputs:
  <out_root>/ModelPredicates/elc_iso_radius_grow/windows/<split>/<class_dir>/<roi_id>/<window_id>_pred.npz
and meta/logs under:
  <out_root>/meta/model_pred_elc_irg_windows/<run_id>/
  <out_root>/logs/model_pred_elc_irg_windows/<run_id>/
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

from .io_utils import map_project_path, setup_logging
from .roi_preprocess_compat import import_ellipsoid_mpnn, merge_one_sample


LOGGER_NAME = "bracs.stability.model_pred_elc_irg_windows"


@dataclass
class PredCfg:
    out_root: Path
    index_parquet: Path
    ckpt: Path
    overwrite: bool = False
    min_nodes: int = 2
    log_run_id: str = ""


def _log_run_id_resolved(g: Dict[str, Any], log_run_id: Optional[str]) -> str:
    return (log_run_id or os.environ.get("BRACS_MODEL_PRED_WINDOWS_RUN_ID") or str(g.get("log_run_id", ""))).strip()


def _resolve_dirs(out_root: Path, run_id: str) -> Dict[str, Path]:
    pred_root = out_root / "ModelPredicates" / "elc_iso_radius_grow" / "windows"
    meta_dir = out_root / "meta" / "model_pred_elc_irg_windows" / run_id
    log_dir = out_root / "logs" / "model_pred_elc_irg_windows" / run_id
    return {"pred_root": pred_root, "meta_dir": meta_dir, "log_dir": log_dir}


def _pred_path(pred_root: Path, *, split: str, class_dir: str, roi_id: str, window_id: str) -> Path:
    return pred_root / str(split) / str(class_dir) / str(roi_id) / f"{window_id}_pred.npz"


def _load_cfg(path: Path) -> PredCfg:
    with path.open("r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi) or {}
    g = raw.get("model_pred_elc_irg_windows", raw) or {}
    index_parquet = map_project_path(Path(str(g["index_parquet"])).expanduser()).resolve()
    if "<RUN_ID>" in str(index_parquet):
        # Auto-pick latest merged graph_windows_index_all.parquet
        anchor = str(index_parquet).replace("<RUN_ID>/graph_windows_index_all.parquet", "").replace("<RUN_ID>", "")
        base = Path(anchor).expanduser().resolve()
        # canonical base ends with ".../meta/build_graph_windows"
        if base.name != "build_graph_windows":
            try:
                parts = list(index_parquet.parts)
                idx = parts.index("build_graph_windows")
                base = Path(*parts[: idx + 1]).expanduser().resolve()
            except Exception:
                base = base
        if not base.is_dir():
            raise FileNotFoundError(f"cannot resolve <RUN_ID>: base dir not found: {base}")
        candidates: List[Path] = []
        for run_dir in sorted([d for d in base.iterdir() if d.is_dir()]):
            q = run_dir / "graph_windows_index_all.parquet"
            if q.is_file():
                candidates.append(q)
        if not candidates:
            raise FileNotFoundError(f"no graph_windows_index_all.parquet found under {base}")
        index_parquet = max(candidates, key=lambda p: p.stat().st_mtime).resolve()
    return PredCfg(
        out_root=map_project_path(Path(g["out_root"]).expanduser()).resolve(),
        index_parquet=index_parquet,
        ckpt=map_project_path(Path(g["ckpt"]).expanduser()).resolve(),
        overwrite=bool(g.get("overwrite", False)),
        min_nodes=int(g.get("min_nodes", 2)),
        log_run_id=str(g.get("log_run_id", "") or "").strip(),
    )


def run(cfg_path: Path, *, shard_idx: int, num_shards: int, log_run_id: Optional[str] = None) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    with cfg_path.open("r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi) or {}
    g = raw.get("model_pred_elc_irg_windows", raw) or {}

    run_id = _log_run_id_resolved(g, log_run_id) or f"predw_{time.strftime('%Y%m%d_%H%M%S')}"
    dirs = _resolve_dirs(cfg.out_root, run_id)
    dirs["log_dir"].mkdir(parents=True, exist_ok=True)
    logger = setup_logging(dirs["log_dir"] / f"shard{int(shard_idx)}of{int(num_shards)}.log", name=LOGGER_NAME)

    logger.info("model_pred_windows start shard=%d/%d run_id=%s", shard_idx, num_shards, run_id)
    logger.info("index=%s ckpt=%s out_root=%s", cfg.index_parquet, cfg.ckpt, cfg.out_root)

    if not cfg.index_parquet.is_file():
        raise FileNotFoundError(f"index_parquet missing: {cfg.index_parquet}")
    if not cfg.ckpt.is_file():
        raise FileNotFoundError(f"ckpt missing: {cfg.ckpt}")

    df = pd.read_parquet(cfg.index_parquet)
    for c in ["window_id", "sample_path", "split", "class_dir", "roi_id"]:
        if c not in df.columns:
            raise ValueError(f"index parquet missing column: {c}")
    if "n_nodes" in df.columns and cfg.min_nodes > 0:
        df = df[df["n_nodes"] >= int(cfg.min_nodes)].reset_index(drop=True)

    df = df.copy()
    df["sample_path"] = df["sample_path"].astype(str)
    df = df.sort_values("sample_path").reset_index(drop=True)
    shard_mask = (df.index.values % int(num_shards)) == int(shard_idx)
    sdf = df.loc[shard_mask].reset_index(drop=True)
    logger.info("rows shard=%d total_rows=%d shard_rows=%d", shard_idx, len(df), len(sdf))

    # Model init (from checkpoint cfg)
    EllipsoidMPNN = import_ellipsoid_mpnn()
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

    for j, row in enumerate(sdf.to_dict(orient="records"), start=1):
        window_id = str(row["window_id"])
        split = str(row["split"])
        class_dir = str(row["class_dir"])
        roi_id = str(row["roi_id"])
        sample_path = map_project_path(Path(str(row["sample_path"]))).resolve()
        out_p = _pred_path(dirs["pred_root"], split=split, class_dir=class_dir, roi_id=roi_id, window_id=window_id)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        if out_p.exists() and (not cfg.overwrite):
            ok_rows.append(
                {
                    "ok": True,
                    "skipped": True,
                    "patch_id": window_id,
                    "window_id": window_id,
                    "sample_path": str(sample_path),
                    "pred_path": str(out_p),
                    "split": split,
                    "class_dir": class_dir,
                    "roi_id": roi_id,
                    "n_nodes": int(row.get("n_nodes", -1)),
                    "n_edges": int(row.get("n_edges", -1)),
                }
            )
            continue

        try:
            z = np.load(sample_path, allow_pickle=False)
            xy = z["xy"].astype(np.float32)
            rho2d = z["rho2d"].astype(np.float32)
            if int(rho2d.shape[1]) != directions:
                raise ValueError(f"rho2d dim mismatch: {rho2d.shape[1]} vs {directions}")

            batch = merge_one_sample(
                xy=xy,
                rho2d=rho2d,
                edge_src=z["edge_src"],
                edge_dst=z["edge_dst"],
                edge_feat=z["edge_feat"],
                mask_area=z["mask_area"],
                device=device,
            )
            with torch.no_grad():
                out = model(
                    batch["x"],
                    edge_src=batch["edge_src"],
                    edge_dst=batch["edge_dst"],
                    edge_feat=batch["edge_feat"],
                )

            np.savez_compressed(
                out_p,
                patch_id=np.array(window_id),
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
                    "patch_id": window_id,
                    "window_id": window_id,
                    "sample_path": str(sample_path),
                    "pred_path": str(out_p),
                    "split": split,
                    "class_dir": class_dir,
                    "roi_id": roi_id,
                    "n_nodes": int(xy.shape[0]),
                    "n_edges": int(int(z["edge_src"].shape[0])),
                }
            )
        except Exception as e:
            fail_rows.append({"window_id": window_id, "sample_path": str(sample_path), "error": str(e)})

        if j <= 3 or j % 500 == 0 or j == len(sdf):
            logger.info("progress %d/%d ok=%d fail=%d", j, len(sdf), len(ok_rows), len(fail_rows))

    elapsed = time.perf_counter() - t0
    dirs["meta_dir"].mkdir(parents=True, exist_ok=True)
    ok_df = pd.DataFrame(ok_rows)
    fail_df = pd.DataFrame(fail_rows)

    out_idx = dirs["meta_dir"] / f"pred_index_shard{int(shard_idx)}of{int(num_shards)}.parquet"
    ok_df.to_parquet(out_idx, index=False)
    fail_csv = dirs["meta_dir"] / f"pred_failures_shard{int(shard_idx)}of{int(num_shards)}.csv"
    fail_df.to_csv(fail_csv, index=False)

    summary = {
        "run_id": run_id,
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "n_total_rows": int(len(df)),
        "n_shard_rows": int(len(sdf)),
        "n_ok": int(len(ok_df)),
        "n_fail": int(len(fail_df)),
        "elapsed_s": round(float(elapsed), 3),
        "index_path": str(out_idx),
        "failures_csv": str(fail_csv),
        "pred_root": str(dirs["pred_root"]),
        "device": str(device),
        "ckpt_path": str(cfg.ckpt),
        "checkpoint_epoch": ckpt.get("epoch"),
        "model_in_dim": int(in_dim),
    }
    (dirs["meta_dir"] / f"pred_summary_shard{int(shard_idx)}of{int(num_shards)}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("model_pred_windows done ok=%d fail=%d elapsed=%.1fs", summary["n_ok"], summary["n_fail"], elapsed)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="BRACS window raw-head prediction (elc_iso_radius_grow)")
    p.add_argument("-c", "--config", type=str, required=True)
    p.add_argument("--shard-idx", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--log-run-id", type=str, default="")
    args = p.parse_args(argv)
    if args.log_run_id:
        os.environ["BRACS_MODEL_PRED_WINDOWS_RUN_ID"] = str(args.log_run_id)
    run(Path(args.config).resolve(), shard_idx=int(args.shard_idx), num_shards=int(args.num_shards), log_run_id=str(args.log_run_id) if args.log_run_id else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

