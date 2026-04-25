"""Sharded parallel runner for per-nucleus N:C computation."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .compute import compute_tile_table
from .io_utils import Dirs, load_config, map_project_path, setup_logging


LOGGER_NAME = "bracs.analysis_ncr"


@dataclass
class RunCfg:
    pred_index_parquet: Path
    out_root: Path
    num_workers: int = 32
    num_shards: int = 32
    directions_2d: int = 36
    diag_eps: float = 1.0e-3
    ncr_definition: str = "strict"
    drop_degenerate: bool = True
    min_nodes: int = 1


def _resolve_pred_index_path(raw_path: str) -> Path:
    # The project is edited locally under:
    #   /home/cheeng/remote_Reconstruction
    # but executed remotely under:
    #   /export/home/bs2021/haocheng/3DReconstruction
    # Keep the config stable and map between these two roots at runtime.
    s = str(raw_path)
    local_root = "/home/cheeng/remote_Reconstruction"
    remote_root = "/export/home/bs2021/haocheng/3DReconstruction"
    if s.startswith(local_root):
        s = remote_root + s[len(local_root) :]
    elif s.startswith(remote_root):
        s = local_root + s[len(remote_root) :]

    p = Path(s)
    if "<RUN_ID>" not in str(p):
        return p.expanduser().resolve()

    # Auto-pick the latest merged pred_index_all.parquet under the conventional meta folder.
    # Example: .../meta/model_pred_elc_irg/<run_id>/pred_index_all.parquet
    base = str(p).replace("<RUN_ID>/pred_index_all.parquet", "").replace("<RUN_ID>", "")
    base_p = Path(base).expanduser().resolve()
    # If user gave the canonical path, base_p ends at ".../meta/model_pred_elc_irg".
    if base_p.name != "model_pred_elc_irg":
        # try to find the anchor
        try:
            parts = list(p.parts)
            idx = parts.index("model_pred_elc_irg")
            base_p = Path(*parts[: idx + 1]).expanduser().resolve()
        except Exception:
            base_p = base_p

    if not base_p.is_dir():
        raise FileNotFoundError(f"cannot resolve <RUN_ID>: base dir not found: {base_p}")

    candidates: List[Path] = []
    for run_dir in sorted([d for d in base_p.iterdir() if d.is_dir()]):
        q = run_dir / "pred_index_all.parquet"
        if q.is_file():
            candidates.append(q)
    if not candidates:
        raise FileNotFoundError(f"no pred_index_all.parquet found under {base_p}")
    # Prefer the most recently modified index to avoid lexicographic quirks
    # (e.g. '..._test...' sorting after '..._all...').
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    return newest.resolve()


def _load_cfg(path: Path) -> RunCfg:
    raw = load_config(path)
    pred_index_parquet = _resolve_pred_index_path(str(raw["pred_index_parquet"]))
    return RunCfg(
        pred_index_parquet=pred_index_parquet,
        out_root=map_project_path(Path(raw["out_root"]).expanduser()).resolve(),
        num_workers=int(raw.get("num_workers", 32)),
        num_shards=int(raw.get("num_shards", raw.get("num_workers", 32))),
        directions_2d=int(raw.get("directions_2d", 36)),
        diag_eps=float(raw.get("diag_eps", 1.0e-3)),
        ncr_definition=str(raw.get("ncr_definition", "strict")),
        drop_degenerate=bool(raw.get("drop_degenerate", True)),
        min_nodes=int(raw.get("min_nodes", 1)),
    )


def _stable_shard(patch_id: str, num_shards: int) -> int:
    h = hashlib.md5(str(patch_id).encode("utf-8")).hexdigest()
    return int(h, 16) % int(num_shards)


def _write_failures_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("patch_id,error\n", encoding="utf-8")
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def compute_shard(cfg_path: Path, *, shard_idx: int) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    dirs = Dirs.make(cfg.out_root)
    logger = setup_logging(dirs.logs, name=LOGGER_NAME)

    import pyarrow.parquet as pq

    if not cfg.pred_index_parquet.is_file():
        raise FileNotFoundError(f"pred_index_parquet missing: {cfg.pred_index_parquet}")

    df = pd.read_parquet(cfg.pred_index_parquet)
    for c in ["patch_id", "sample_path", "pred_path"]:
        if c not in df.columns:
            raise ValueError(f"pred index missing column: {c}")
    if "n_nodes" in df.columns and cfg.min_nodes > 0:
        # Some indices (especially skip-only rebuilds) may store unknown node counts as -1.
        # Keep those rows and let compute_tile_table decide after loading the sample.
        nn = df["n_nodes"]
        keep = nn.isna() | (nn.astype("float64") < 0) | (nn.astype("float64") >= float(cfg.min_nodes))
        df = df.loc[keep].reset_index(drop=True)

    # Deterministic sharding: md5(patch_id) % num_shards
    num_shards = int(cfg.num_shards)
    shard_mask = df["patch_id"].astype(str).apply(lambda s: _stable_shard(s, num_shards) == int(shard_idx))
    sdf = df.loc[shard_mask].reset_index(drop=True)

    out_p = dirs.tables / f"ncr_per_nucleus_shard_{int(shard_idx):03d}_of_{int(num_shards):03d}.parquet"
    fail_p = dirs.meta / f"failures_shard_{int(shard_idx):03d}_of_{int(num_shards):03d}.csv"

    failures: List[Dict[str, Any]] = []
    n_tiles = int(len(sdf))
    n_tiles_ok = 0
    n_tiles_fail = 0
    n_rows = 0
    degenerate_tiles = 0

    writer: Optional[pq.ParquetWriter] = None
    t0 = time.perf_counter()

    for j, row in enumerate(sdf.to_dict(orient="records"), start=1):
        patch_id = str(row["patch_id"])
        split = str(row.get("split", "")) or patch_id.split("/", 1)[0]
        class_dir = str(row.get("class_dir", "")) or patch_id.split("/", 3)[1]
        res = compute_tile_table(
            patch_id=patch_id,
            split=split,
            class_dir=class_dir,
            sample_path=Path(str(row["sample_path"])).resolve(),
            pred_path=Path(str(row["pred_path"])).resolve(),
            diag_eps=float(cfg.diag_eps),
            ncr_definition=str(cfg.ncr_definition),
            drop_degenerate=bool(cfg.drop_degenerate),
            min_nodes=int(cfg.min_nodes),
        )
        if not res.ok:
            failures.append({"patch_id": patch_id, "error": res.error})
            n_tiles_fail += 1
            continue

        if res.table is None or res.table.num_rows == 0:
            n_tiles_ok += 1
            continue

        if writer is None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(out_p, res.table.schema, compression="zstd")
        writer.write_table(res.table)
        n_rows += int(res.table.num_rows)
        n_tiles_ok += 1

        if j <= 3 or j % 500 == 0 or j == n_tiles:
            logger.info(
                "shard %d/%d progress %d/%d tiles_ok=%d tiles_fail=%d rows=%d",
                shard_idx,
                num_shards,
                j,
                n_tiles,
                n_tiles_ok,
                n_tiles_fail,
                n_rows,
            )

    if writer is not None:
        writer.close()

    _write_failures_csv(fail_p, failures)
    elapsed = time.perf_counter() - t0
    summary = {
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "pred_index_parquet": str(cfg.pred_index_parquet),
        "out_parquet": str(out_p),
        "failures_csv": str(fail_p),
        "n_tiles": int(n_tiles),
        "n_tiles_ok": int(n_tiles_ok),
        "n_tiles_fail": int(n_tiles_fail),
        "n_rows": int(n_rows),
        "elapsed_s": round(float(elapsed), 3),
        "cfg": {
            "diag_eps": float(cfg.diag_eps),
            "ncr_definition": str(cfg.ncr_definition),
            "drop_degenerate": bool(cfg.drop_degenerate),
            "min_nodes": int(cfg.min_nodes),
        },
    }
    (dirs.meta / f"compute_summary_shard_{int(shard_idx):03d}_of_{int(num_shards):03d}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed

    p = argparse.ArgumentParser(description="Compute per-nucleus N:C tables (parallel)")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    cfg = _load_cfg(cfg_path)
    dirs = Dirs.make(cfg.out_root)
    logger = setup_logging(dirs.logs, name=LOGGER_NAME)

    logger.info("analysis_ncr compute start index=%s out_root=%s", cfg.pred_index_parquet, cfg.out_root)
    logger.info("workers=%d shards=%d ncr=%s drop_degenerate=%s", cfg.num_workers, cfg.num_shards, cfg.ncr_definition, cfg.drop_degenerate)

    t0 = time.perf_counter()
    summaries: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=int(cfg.num_workers)) as ex:
        futs = [ex.submit(compute_shard, cfg_path, shard_idx=i) for i in range(int(cfg.num_shards))]
        for fut in as_completed(futs):
            summaries.append(fut.result())

    elapsed = time.perf_counter() - t0
    summaries = sorted(summaries, key=lambda d: int(d["shard_idx"]))
    (dirs.meta / "compute_manifest.json").write_text(
        json.dumps(
            {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "config": str(cfg_path),
                "pred_index_parquet": str(cfg.pred_index_parquet),
                "out_root": str(cfg.out_root),
                "elapsed_s": round(float(elapsed), 3),
                "summaries": summaries,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info("analysis_ncr compute done elapsed=%.1fs", elapsed)
    return 0

