"""Merge sharded indices for build_graph_windows and predict_windows."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .io_utils import map_project_path


def _newest_run_dir(base: Path) -> Path:
    runs = [d for d in base.iterdir() if d.is_dir()]
    if not runs:
        raise FileNotFoundError(f"no run dirs under {base}")
    return max(runs, key=lambda p: p.stat().st_mtime)


def merge_build_graph(out_root: Path, *, run_id: Optional[str] = None) -> Dict[str, Any]:
    out_root = map_project_path(Path(out_root)).resolve()
    base = out_root / "meta" / "build_graph_windows"
    if not base.is_dir():
        raise FileNotFoundError(f"missing build_graph_windows meta dir: {base}")
    run_dir = (base / str(run_id)).resolve() if run_id else _newest_run_dir(base).resolve()
    parts = sorted(run_dir.glob("graph_windows_index_shard*of*.parquet"))
    if not parts:
        parts = sorted(run_dir.glob("graph_windows_index_shard*of*.csv"))
    if not parts:
        raise FileNotFoundError(f"no graph_windows_index_shard* in {run_dir}")
    dfs: List[pd.DataFrame] = []
    for p in parts:
        dfs.append(pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)
    if "window_id" in df.columns:
        df = df.drop_duplicates(subset=["window_id"], keep="first").reset_index(drop=True)
    out_pq = run_dir / "graph_windows_index_all.parquet"
    df.to_parquet(out_pq, index=False)
    summary = {
        "kind": "build_graph_windows",
        "out_root": str(out_root),
        "run_dir": str(run_dir),
        "n_rows": int(len(df)),
        "out_parquet": str(out_pq),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parts": [str(p) for p in parts],
    }
    (run_dir / "graph_windows_index_all_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def merge_predict(out_root: Path, *, run_id: Optional[str] = None) -> Dict[str, Any]:
    out_root = map_project_path(Path(out_root)).resolve()
    base = out_root / "meta" / "model_pred_elc_irg_windows"
    if not base.is_dir():
        raise FileNotFoundError(f"missing model_pred_elc_irg_windows meta dir: {base}")
    run_dir = (base / str(run_id)).resolve() if run_id else _newest_run_dir(base).resolve()
    parts = sorted(run_dir.glob("pred_index_shard*of*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no pred_index_shard* in {run_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    if "window_id" in df.columns:
        df = df.drop_duplicates(subset=["window_id"], keep="first").reset_index(drop=True)
    out_pq = run_dir / "pred_index_all.parquet"
    df.to_parquet(out_pq, index=False)
    summary = {
        "kind": "predict_windows",
        "out_root": str(out_root),
        "run_dir": str(run_dir),
        "n_rows": int(len(df)),
        "out_parquet": str(out_pq),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parts": [str(p) for p in parts],
    }
    (run_dir / "pred_index_all_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Merge build_graph_windows / predict_windows shard indices")
    p.add_argument("--out-root", type=str, required=True)
    p.add_argument("--kind", type=str, choices=["build_graph", "predict"], required=True)
    p.add_argument("--run-id", type=str, default="")
    args = p.parse_args(argv)
    run_id = str(args.run_id).strip() or None
    if args.kind == "build_graph":
        merge_build_graph(Path(args.out_root), run_id=run_id)
    else:
        merge_predict(Path(args.out_root), run_id=run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

