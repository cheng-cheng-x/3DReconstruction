"""Merge pred_index_shard*of* into pred_index_all.parquet + run_manifest.json."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import yaml


def _meta_dir(out_root: Path, run_id: str) -> Path:
    r = (run_id or "").strip()
    if not r:
        raise ValueError("run_id required (for meta/model_pred_elc_irg/<run_id>)")
    return out_root / "meta" / "model_pred_elc_irg" / r


def _glob_index(meta: Path, num_shards: int) -> List[Path]:
    rx = re.compile(re.escape(f"of{int(num_shards)}") + r"\.(parquet|csv)$")
    paths = [p for p in meta.iterdir() if p.is_file() and p.name.startswith("pred_index_shard") and rx.search(p.name)]
    pq = sorted([p for p in paths if p.suffix == ".parquet"])
    if pq:
        return pq
    return sorted([p for p in paths if p.suffix == ".csv"])


def merge(cfg_path: Path, *, run_id: str, num_shards: int) -> Path:
    with cfg_path.open("r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi)
    g = raw.get("model_pred_elc_irg", raw)
    out_root = Path(g["out_root"]).resolve()
    meta = _meta_dir(out_root, run_id)
    meta.mkdir(parents=True, exist_ok=True)

    shards = _glob_index(meta, int(num_shards))
    if len(shards) < int(num_shards):
        raise FileNotFoundError(f"expected {num_shards} shard index files under {meta}, got {len(shards)}")

    dfs: List[pd.DataFrame] = []
    for p in shards:
        if p.suffix == ".parquet":
            dfs.append(pd.read_parquet(p))
        else:
            dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)
    if "patch_id" in df.columns:
        df = df.drop_duplicates(subset=["patch_id"], keep="first").reset_index(drop=True)

    out_p = meta / "pred_index_all.parquet"
    try:
        df.to_parquet(out_p, index=False)
    except Exception:
        out_p = meta / "pred_index_all.csv"
        df.to_csv(out_p, index=False)

    manifest = {
        "run_id": run_id,
        "num_shards": int(num_shards),
        "n_rows": int(len(df)),
        "merged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pred_index_all": str(out_p),
    }
    (meta / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_p


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Merge model predicate shard indices")
    p.add_argument("-c", "--config", type=str, required=True)
    p.add_argument("--run-id", type=str, required=True)
    p.add_argument("--num-shards", type=int, default=6)
    args = p.parse_args(argv)
    merge(Path(args.config), run_id=str(args.run_id), num_shards=int(args.num_shards))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

