from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


def migrate_path(s: str) -> str:
    src = "/export/home/bs2021/haocheng/3DReconstruction/Raw_Data/"
    dst = "/export/home/bs2021/haocheng/Data/3DReconstruction/Raw_Data/"
    return s.replace(src, dst)


def resolve_image_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    q = Path(migrate_path(path_str))
    return q if q.exists() else p


def resolve_run_root(cfg: Dict[str, Any], run_id: str) -> Path:
    out = Path(str(cfg["output_root"]))
    cancer = str(cfg["cancer_type"]).upper()
    run_root = out / cancer / run_id
    if not run_root.exists():
        raise FileNotFoundError(f"run root not found: {run_root}")
    return run_root


@dataclass
class EllipsoidZ0_MultiHead_NucZSoftSplitDirs:
    root: Path
    data: Path
    checkpoints: Path
    predictions: Path
    figures: Path
    logs: Path
    meta: Path
    visualizations: Path


def ensure_ellipsoid_z0_multihead_nuczsoft_dirs(run_root: Path) -> EllipsoidZ0_MultiHead_NucZSoftSplitDirs:
    root = run_root / "Ellipsoid_Z0_MultiHead_NucZSoft"
    d = EllipsoidZ0_MultiHead_NucZSoftSplitDirs(
        root=root,
        data=root / "Data",
        checkpoints=root / "Checkpoints",
        predictions=root / "Predictions",
        figures=root / "Figures",
        logs=root / "Logs",
        meta=root / "Meta",
        visualizations=root / "Visualizations",
    )
    for p in [d.root, d.data, d.checkpoints, d.predictions, d.figures, d.logs, d.meta, d.visualizations]:
        p.mkdir(parents=True, exist_ok=True)
    return d


def has_data_cache(data_dir: Path) -> bool:
    idx_all = data_dir / "index_all.parquet"
    idx_train = data_dir / "index_train.parquet"
    idx_val = data_dir / "index_val.parquet"
    idx_test = data_dir / "index_test.parquet"
    sample_dir = data_dir / "samples"
    return idx_all.exists() and idx_train.exists() and idx_val.exists() and idx_test.exists() and sample_dir.exists() and any(sample_dir.glob("*.npz"))


def copy_data_tree_if_needed(src_data_dir: Path, dst_data_dir: Path) -> bool:
    if not src_data_dir.exists():
        return False
    if has_data_cache(dst_data_dir):
        return True
    dst_data_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "index_all.parquet",
        "index_all.csv",
        "index_train.parquet",
        "index_train.csv",
        "index_val.parquet",
        "index_val.csv",
        "index_test.parquet",
        "index_test.csv",
        "index_smoke.parquet",
        "index_smoke.csv",
        "split_summary.json",
    ]:
        s = src_data_dir / name
        if s.exists():
            shutil.copy2(s, dst_data_dir / name)
    src_samples = src_data_dir / "samples"
    dst_samples = dst_data_dir / "samples"
    if src_samples.exists():
        if dst_samples.exists():
            shutil.rmtree(dst_samples)
        shutil.copytree(src_samples, dst_samples)
    return has_data_cache(dst_data_dir)
