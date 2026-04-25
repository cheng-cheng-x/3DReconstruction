from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


def write_dataset_stats(rows: List[Dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "cancer_type",
        "n_slides",
        "n_patches",
        "n_seg_failures",
        "failure_rate",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(out_csv, index=False)


def summarize_seg_runs(seg_roots: Iterable[Path], out_csv: Path) -> None:
    data = []
    for root in seg_roots:
        nuclei_path = root / "Predictions" / "nuclei.parquet"
        fail_path = root / "Meta" / "segment_failures.csv"
        if not nuclei_path.exists() or not fail_path.exists():
            continue
        df_n = pd.read_parquet(nuclei_path, columns=["patch_id"])
        df_f = pd.read_csv(fail_path)
        n_patches = int(df_n["patch_id"].nunique()) if not df_n.empty else 0
        data.append(
            {
                "run_root": str(root),
                "n_cells": int(len(df_n)),
                "n_patches": n_patches,
                "n_failures": int(len(df_f)),
            }
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data, columns=["run_root", "n_cells", "n_patches", "n_failures"]).to_csv(out_csv, index=False)
