from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


def resolve_run_root(cfg: Dict[str, Any], run_id: str) -> Path:
    out = Path(str(cfg["output_root"]))
    cancer = str(cfg["cancer_type"]).upper()
    run_root = out / cancer / run_id
    if not run_root.exists():
        raise FileNotFoundError(f"run root not found: {run_root}")
    return run_root


@dataclass
class EllipsoidLocalPackingDensityZOptunaDirs:
    root: Path
    study: Path
    trials: Path
    logs: Path
    meta: Path
    visualizations: Path


def ensure_ellipsoid_local_packing_densityz_optuna_dirs(run_root: Path, experiment_name: str | None = None) -> EllipsoidLocalPackingDensityZOptunaDirs:
    base = run_root / "Ellipsoid_Local_Packing_DensityZ_Optuna"
    exp = str(experiment_name or "default").strip() or "default"
    root = base / exp
    d = EllipsoidLocalPackingDensityZOptunaDirs(
        root=root,
        study=root / "Study",
        trials=root / "Trials",
        logs=root / "Logs",
        meta=root / "Meta",
        visualizations=root / "Visualizations",
    )
    for p in [d.root, d.study, d.trials, d.logs, d.meta, d.visualizations]:
        p.mkdir(parents=True, exist_ok=True)
    return d
