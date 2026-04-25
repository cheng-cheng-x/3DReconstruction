from __future__ import annotations

import os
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


def resolve_elc_iso_radius_grow_workspace(cfg: Dict[str, Any], run_id: str) -> Path:
    """Parent directory for ``Ellipsoid_Layer_Continuation_IsoRadiusGrow`` (and workspace ``Logs``).

    Default (empty ``elc_iso_radius_grow.output_workspace``): ``run_root`` itself.
    Otherwise: ``run_root / <output_workspace>`` (single relative segment, no ``..``).
    ``Ellipsoid_Layer_Continuation`` for symlink reuse stays under ``run_root``.
    """
    run_root = resolve_run_root(cfg, run_id)
    zcfg = cfg.get("elc_iso_radius_grow")
    if not isinstance(zcfg, dict):
        return run_root
    sub = str(zcfg.get("output_workspace") or "").strip().strip("/\\")
    if not sub or sub == ".":
        return run_root
    if ".." in Path(sub).parts:
        raise ValueError(f"invalid elc_iso_radius_grow.output_workspace={sub!r}")
    ws = run_root / sub
    ws.mkdir(parents=True, exist_ok=True)
    return ws


@dataclass
class EllipsoidLayerContinuationDirs:
    root: Path
    data: Path
    checkpoints: Path
    predictions: Path
    figures: Path
    logs: Path
    meta: Path
    visualizations: Path


def ensure_elc_iso_radius_grow_dirs(workspace_root: Path) -> EllipsoidLayerContinuationDirs:
    """Create method dirs under ``workspace_root`` (see ``resolve_elc_iso_radius_grow_workspace``)."""
    root = workspace_root / "Ellipsoid_Layer_Continuation_IsoRadiusGrow"
    d = EllipsoidLayerContinuationDirs(
        root=root,
        data=root / "Data",
        checkpoints=root / "Checkpoints",
        predictions=root / "Predictions",
        figures=root / "Figures",
        logs=root / "Logs",
        meta=root / "Meta",
        visualizations=root / "Visualizations_NucleusCell",
    )
    # Do not mkdir d.data here: build may replace it with a symlink to DensityZ/Data.
    for p in [d.root, d.checkpoints, d.predictions, d.figures, d.logs, d.meta, d.visualizations]:
        p.mkdir(parents=True, exist_ok=True)
    return d


def has_data_cache(data_dir: Path) -> bool:
    idx_all = data_dir / "index_all.parquet"
    idx_train = data_dir / "index_train.parquet"
    idx_val = data_dir / "index_val.parquet"
    idx_test = data_dir / "index_test.parquet"
    sample_dir = data_dir / "samples"
    return (
        idx_all.exists()
        and idx_train.exists()
        and idx_val.exists()
        and idx_test.exists()
        and sample_dir.exists()
        and any(sample_dir.glob("*.npz"))
    )


def symlink_data_tree_if_possible(src_data_dir: Path, dst_data_dir: Path) -> bool:
    """Symlink ``dst_data_dir`` to ``src_data_dir`` iff the latter is a complete cache.

    The model input for Ellipsoid_Layer_Continuation_IsoRadiusGrow is identical to the
    prior Ellipsoid_Layer_Continuation build, so reusing via symlink avoids duplicating
    thousands of per-patch ``.npz`` files.

    If ``dst_data_dir`` already exists but is *not* a complete cache (for example an
    aborted mask rebuild that only created ``samples/``), it is removed so the symlink
    to the good ``src_data_dir`` can be created. Otherwise a stale partial tree would
    permanently block reuse and force the slow mask+manifest fallback.
    """
    if not src_data_dir.exists() or not has_data_cache(src_data_dir):
        return False
    dst_data_dir.parent.mkdir(parents=True, exist_ok=True)
    if dst_data_dir.exists() or dst_data_dir.is_symlink():
        if has_data_cache(dst_data_dir):
            return True
        try:
            if dst_data_dir.is_symlink() or dst_data_dir.is_file():
                dst_data_dir.unlink(missing_ok=True)
            else:
                shutil.rmtree(dst_data_dir)
        except OSError:
            return False
    try:
        rel = os.path.relpath(src_data_dir, start=dst_data_dir.parent)
        dst_data_dir.symlink_to(rel, target_is_directory=True)
    except OSError:
        return False
    return has_data_cache(dst_data_dir)


def symlink_layer_continuation_data_if_possible(run_root: Path, dst_data_dir: Path) -> bool:
    """Prefer the already-built Ellipsoid_Layer_Continuation/Data as the data source."""
    return symlink_data_tree_if_possible(
        src_data_dir=run_root / "Ellipsoid_Layer_Continuation" / "Data",
        dst_data_dir=dst_data_dir,
    )


def symlink_densityz_data_if_possible(run_root: Path, dst_data_dir: Path) -> bool:
    """Back-compat: symlink to ../Ellipsoid_Local_Packing_DensityZ/Data if it exists."""
    return symlink_data_tree_if_possible(
        src_data_dir=run_root / "Ellipsoid_Local_Packing_DensityZ" / "Data",
        dst_data_dir=dst_data_dir,
    )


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
