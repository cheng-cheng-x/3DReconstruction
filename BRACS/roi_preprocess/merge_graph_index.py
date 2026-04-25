"""Merge graph_tiles_index_shard* into roi_index_{all,train,val,test}.parquet (no re-split)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional

import pandas as pd
import yaml


def _graph_meta_dir(out_root: Path, log_run_id: str) -> Path:
    r = (log_run_id or "").strip()
    if r:
        return out_root / "meta" / "build_graph_tiles" / r
    return out_root / "meta"


def _glob_shard_index_paths(meta: Path, num_shards: Optional[int]) -> List[Path]:
    paths = sorted(
        p
        for p in meta.iterdir()
        if p.is_file() and p.name.startswith("graph_tiles_index_shard") and "of" in p.name
    )
    if num_shards is not None and paths:
        rx = re.compile(
            re.escape(f"of{int(num_shards)}")
            + r"\.(parquet|csv)$"
        )
        paths = [p for p in paths if rx.search(p.name)]
    pq = [p for p in paths if p.suffix == ".parquet"]
    if pq:
        return sorted(pq)
    return sorted(p for p in paths if p.suffix == ".csv")


def merge_to_parquet(
    out_root: Path,
    *,
    log_run_id: str = "",
    num_shards_expected: Optional[int] = None,
) -> Path:
    meta = _graph_meta_dir(out_root, log_run_id)
    if not meta.is_dir():
        raise FileNotFoundError(f"meta dir not found: {meta}")
    paths: List[Path] = _glob_shard_index_paths(meta, num_shards_expected)
    if not paths:
        raise FileNotFoundError(f"no graph_tiles_index_shard*of* under {meta}")
    n_exp = int(num_shards_expected) if num_shards_expected is not None else None
    if n_exp is not None and len(paths) < n_exp:
        raise FileNotFoundError(
            f"expected {n_exp} shard index files, found {len(paths)}: {paths}"
        )

    dfs: List[pd.DataFrame] = []
    for p in paths:
        if p.suffix == ".parquet":
            dfs.append(pd.read_parquet(p))
        else:
            dfs.append(pd.read_csv(p))
    all_df = pd.concat(dfs, ignore_index=True)
    if "tile_id" in all_df.columns:
        n0 = len(all_df)
        all_df = all_df.drop_duplicates(subset=["tile_id"], keep="first").reset_index(drop=True)
        if len(all_df) < n0:
            pass  # log optional

    out_p = meta / "roi_index_all.parquet"
    try:
        all_df.to_parquet(out_p, index=False)
    except Exception:
        out_p = meta / "roi_index_all.csv"
        all_df.to_csv(out_p, index=False)

    for sp in ("train", "val", "test"):
        sub = all_df[all_df["split"] == sp] if "split" in all_df.columns else all_df.head(0)
        try:
            sub.to_parquet(meta / f"roi_index_{sp}.parquet", index=False)
        except Exception:
            sub.to_csv(meta / f"roi_index_{sp}.csv", index=False)

    summary = {
        "n_all": int(len(all_df)),
        "n_train": int((all_df["split"] == "train").sum()) if "split" in all_df.columns else 0,
        "n_val": int((all_df["split"] == "val").sum()) if "split" in all_df.columns else 0,
        "n_test": int((all_df["split"] == "test").sum()) if "split" in all_df.columns else 0,
        "index_all": str(out_p),
        "log_run_id": (log_run_id or "").strip(),
        "meta_dir": str(meta),
    }
    (meta / "roi_index_split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out_p


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", type=str, required=True)
    p.add_argument("--num-shards", type=int, default=24)
    p.add_argument(
        "--log-run-id", type=str, default="",
        help="与 build_graph_tiles 的 --log-run-id 一致，合并 meta/build_graph_tiles/<id>/",
    )
    args = p.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as fi:
        raw = yaml.safe_load(fi)
    g = raw.get("build_graph_tiles", raw)
    out_root = Path(g["out_root"])
    lrid = (args.log_run_id or g.get("log_run_id") or "").strip()
    merge_to_parquet(
        out_root,
        log_run_id=lrid,
        num_shards_expected=int(args.num_shards),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
