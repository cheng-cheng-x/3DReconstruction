"""Merge shard parquet tables and write summary CSVs + run manifest."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .io_utils import Dirs, load_config, map_project_path, setup_logging


LOGGER_NAME = "bracs.analysis_ncr"


CLASS7_ORDER = ["N", "PB", "UDH", "FEA", "ADH", "DCIS", "IC"]
GROUP3_ORDER = ["Benign", "Atypical", "Malignant"]

_CLASS7_TO_GROUP3 = {
    "N": "Benign",
    "PB": "Benign",
    "UDH": "Atypical",
    "FEA": "Atypical",
    "ADH": "Atypical",
    "DCIS": "Malignant",
    "IC": "Malignant",
}


def _label7_from_class_dir(class_dir: str) -> str:
    s = str(class_dir)
    if "_" in s:
        return s.split("_", 1)[1]
    return s


def _fill_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Recover label_7/label_3 when missing/empty by parsing class_dir."""
    if "label_7" not in df.columns:
        df["label_7"] = ""
    if "label_3" not in df.columns:
        df["label_3"] = ""

    l7 = df["label_7"].astype(str).fillna("")
    if "class_dir" in df.columns:
        need7 = l7.str.len().eq(0)
        if need7.any():
            df.loc[need7, "label_7"] = df.loc[need7, "class_dir"].astype(str).map(_label7_from_class_dir)

    l7 = df["label_7"].astype(str).fillna("")
    l3 = df["label_3"].astype(str).fillna("")
    need3 = l3.str.len().eq(0)
    if need3.any():
        df.loc[need3, "label_3"] = l7.map(lambda x: _CLASS7_TO_GROUP3.get(str(x), ""))
    return df


def _quantiles(x: pd.Series) -> Dict[str, float]:
    x = x.dropna()
    if len(x) == 0:
        return {"n": 0, "median": float("nan"), "p25": float("nan"), "p75": float("nan"), "p90": float("nan"), "mean": float("nan")}
    return {
        "n": int(len(x)),
        "median": float(x.median()),
        "p25": float(x.quantile(0.25)),
        "p75": float(x.quantile(0.75)),
        "p90": float(x.quantile(0.90)),
        "mean": float(x.mean()),
    }


def _summary(df: pd.DataFrame, *, label_col: str, order: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for split in ["train", "val", "test"]:
        sdf = df[df["split"] == split]
        for lab in order:
            x = sdf[sdf[label_col] == lab]
            q = _quantiles(x["nc_ratio"])
            deg_cnt = int(x["degenerate"].sum()) if "degenerate" in x.columns else 0
            rows.append(
                {
                    "split": split,
                    "label": lab,
                    **q,
                    "degenerate_cnt": int(deg_cnt),
                    "degenerate_frac": float(deg_cnt / max(int(q["n"]), 1)),
                }
            )
    return pd.DataFrame(rows)


def merge(cfg_path: Path, *, run_id: str = "") -> Path:
    raw = load_config(cfg_path)
    out_root = map_project_path(Path(raw["out_root"]).expanduser()).resolve()
    dirs = Dirs.make(out_root)
    logger = setup_logging(dirs.logs, name=LOGGER_NAME)

    num_shards = int(raw.get("num_shards", raw.get("num_workers", 32)))
    shards: List[Path] = []
    for i in range(num_shards):
        p = dirs.tables / f"ncr_per_nucleus_shard_{i:03d}_of_{num_shards:03d}.parquet"
        if p.is_file():
            shards.append(p)
    if len(shards) != num_shards:
        raise FileNotFoundError(f"expected {num_shards} shard parquet files under {dirs.tables}, got {len(shards)}")

    logger.info("merge start shards=%d out_root=%s", num_shards, out_root)
    df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    df = _fill_labels(df)

    out_all = dirs.tables / "ncr_all.parquet"
    df.to_parquet(out_all, index=False)

    # Summaries
    sum7 = _summary(df, label_col="label_7", order=CLASS7_ORDER)
    sum3 = _summary(df, label_col="label_3", order=GROUP3_ORDER)
    sum7.to_csv(dirs.tables / "ncr_summary_by_class7.csv", index=False)
    sum3.to_csv(dirs.tables / "ncr_summary_by_group3.csv", index=False)

    manifest = {
        "run_id": run_id or time.strftime("ncr_%Y%m%d_%H%M%S"),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": str(cfg_path),
        "out_root": str(out_root),
        "n_rows": int(len(df)),
        "n_shards": int(num_shards),
        "ncr_all": str(out_all),
        "summary_by_class7": str(dirs.tables / "ncr_summary_by_class7.csv"),
        "summary_by_group3": str(dirs.tables / "ncr_summary_by_group3.csv"),
        "nc_ratio_nan_frac": float(np.mean(pd.isna(df["nc_ratio"]).values)) if "nc_ratio" in df.columns and len(df) else 0.0,
    }
    (dirs.meta / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("merge done rows=%d", len(df))
    return out_all


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Merge BRACS N:C shard tables")
    p.add_argument("-c", "--config", type=str, required=True)
    p.add_argument("--run-id", type=str, default="")
    args = p.parse_args(argv)
    merge(Path(args.config), run_id=str(args.run_id or ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

