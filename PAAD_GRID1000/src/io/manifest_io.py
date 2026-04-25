from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

REQUIRED_PATCH_MANIFEST_COLS = [
    "patch_id",
    "cancer_type",
    "source_image",
    "image_path",
    "width",
    "height",
    "left",
    "top",
    "patch_size",
    "tissue_ratio",
    "split",
    "seed",
    "svs_level",
]

REQUIRED_NUCLEI_COLS = [
    "patch_id",
    "cell_id",
    "x",
    "y",
    "area",
    "r_nuc",
    "centroid_x",
    "centroid_y",
]

REQUIRED_PATCH_INDEX_COLS = [
    "patch_id",
    "mask_path",
    "flow_path",
    "n_cells",
    "mask_shape",
    "flow_shape",
    "flow_dtype",
    "mask_dtype",
    "save_mode",
    "status",
    "elapsed_ms",
    "backend",
]


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    df = pd.read_csv(path)
    if "svs_level" not in df.columns:
        df["svs_level"] = 0
    missing = [c for c in REQUIRED_PATCH_MANIFEST_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    return df


def write_manifest_csv(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=REQUIRED_PATCH_MANIFEST_COLS).to_csv(path, index=False)


def write_source_summary_csv(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "source_image",
        "n_patches_selected",
        "n_candidates",
        "tissue_coverage_est",
        "read_level",
        "n_grid_total",
        "n_grid_pass_qc",
        "n_grid_reject_qc",
        "n_worker_failures",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def write_nuclei_parquet(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=REQUIRED_NUCLEI_COLS)
    df.to_parquet(path, index=False)


def write_patch_index_parquet(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=REQUIRED_PATCH_INDEX_COLS)
    df.to_parquet(path, index=False)


def read_nuclei_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"nuclei parquet not found: {path}")
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED_NUCLEI_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"nuclei parquet missing columns: {missing}")
    return df


def merge_patch_manifests(manifest_paths: Iterable[Path], out_path: Path) -> pd.DataFrame:
    parts = []
    for p in manifest_paths:
        df = load_manifest(p)
        parts.append(df)
    if not parts:
        raise RuntimeError("no manifests to merge")
    merged = pd.concat(parts, ignore_index=True)
    merged.to_parquet(out_path, index=False)
    return merged
