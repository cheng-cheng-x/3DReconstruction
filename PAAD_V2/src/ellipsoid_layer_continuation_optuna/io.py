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
class EllipsoidLayerContinuationOptunaDirs:
    root: Path
    study: Path
    trials: Path
    trial_models: Path
    best_model: Path
    top_models: Path
    logs: Path
    meta: Path


def ensure_ellipsoid_layer_continuation_optuna_dirs(
    run_root: Path,
    experiment_name: str | None = None,
) -> EllipsoidLayerContinuationOptunaDirs:
    base = run_root / "Ellipsoid_Layer_Continuation_Optuna"
    exp = str(experiment_name or "default").strip() or "default"
    root = base / exp
    d = EllipsoidLayerContinuationOptunaDirs(
        root=root,
        study=root / "Study",
        trials=root / "Trials",
        trial_models=root / "Trial_Models",
        best_model=root / "Best_Model",
        top_models=root / "Top_Models",
        logs=root / "Logs",
        meta=root / "Meta",
    )
    for p in [d.root, d.study, d.trials, d.trial_models, d.best_model, d.top_models, d.logs, d.meta]:
        p.mkdir(parents=True, exist_ok=True)
    return d
