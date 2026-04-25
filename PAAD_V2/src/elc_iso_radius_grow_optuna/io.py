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
class ElcIsoRadiusGrowOptunaDirs:
    root: Path
    study: Path
    trials: Path
    trial_models: Path
    best_model: Path
    top_models: Path
    logs: Path
    meta: Path


def ensure_elc_iso_radius_grow_optuna_dirs(
    run_root: Path,
    experiment_name: str | None = None,
) -> ElcIsoRadiusGrowOptunaDirs:
    """Directory layout for the IsoRadiusGrow target-driven Optuna runs.

    This method only ever uses the target-driven S_val objective, so the base
    folder is named accordingly. Kept separate from the legacy
    ``Ellipsoid_Layer_Continuation_Optuna[_Target]`` trees to avoid mixing
    results across methods.
    """
    base = run_root / "Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target"
    exp = str(experiment_name or "default").strip() or "default"
    root = base / exp
    d = ElcIsoRadiusGrowOptunaDirs(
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
