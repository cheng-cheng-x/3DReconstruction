from __future__ import annotations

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
class EllipsoidDirs:
    root: Path
    data: Path
    checkpoints: Path
    predictions: Path
    figures: Path
    logs: Path
    meta: Path
    visualizations: Path


def ensure_ellipsoid_dirs(run_root: Path) -> EllipsoidDirs:
    root = run_root / "Ellipsoid"
    d = EllipsoidDirs(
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


def has_data_cache(dirs: EllipsoidDirs) -> bool:
    idx = dirs.data / "index.parquet"
    smoke = dirs.data / "index_smoke.parquet"
    sample_dir = dirs.data / "samples"
    return idx.exists() and smoke.exists() and sample_dir.exists() and any(sample_dir.glob("*.npz"))
