from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


@dataclass
class RunDirs:
    run_root: Path
    predictions: Path
    meta: Path
    cellpose: Path
    cellpose_masks_npy: Path
    cellpose_flows_npy: Path
    logs: Path


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_run_dirs(output_root: Path, cancer: str, run_id: str) -> RunDirs:
    run_root = output_root / cancer.upper() / run_id
    predictions = run_root / "Predictions"
    meta = run_root / "Meta"
    cellpose = run_root / "Cellpose"
    cellpose_masks_npy = cellpose / "masks_npy"
    cellpose_flows_npy = cellpose / "flows_npy"
    logs = run_root / "Logs"
    for p in [run_root, predictions, meta, cellpose, cellpose_masks_npy, cellpose_flows_npy, logs]:
        p.mkdir(parents=True, exist_ok=True)
    return RunDirs(
        run_root=run_root,
        predictions=predictions,
        meta=meta,
        cellpose=cellpose,
        cellpose_masks_npy=cellpose_masks_npy,
        cellpose_flows_npy=cellpose_flows_npy,
        logs=logs,
    )


def generate_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def compute_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_env_versions(path: Path) -> None:
    rows = [
        f"python={sys.version.replace(os.linesep, ' ')}",
        f"platform={platform.platform()}",
    ]
    try:
        import pandas as pd

        rows.append(f"pandas={pd.__version__}")
    except Exception:
        rows.append("pandas=not_available")
    try:
        import zarr

        rows.append(f"zarr={zarr.__version__}")
    except Exception:
        rows.append("zarr=not_available")
    try:
        import pyarrow

        rows.append(f"pyarrow={pyarrow.__version__}")
    except Exception:
        rows.append("pyarrow=not_available")
    try:
        import cellpose

        rows.append(f"cellpose={cellpose.__version__}")
    except Exception:
        rows.append("cellpose=not_available")
    try:
        rows.append(f"torch={torch.__version__}")
    except Exception:
        rows.append("torch=not_available")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def snapshot_run_meta(cfg: Dict[str, Any], cfg_path: Path, meta_dir: Path) -> None:
    save_yaml(cfg, meta_dir / "run_config.yaml")
    write_env_versions(meta_dir / "env_versions.txt")
    manifest_path = Path(str(cfg.get("manifest_path", "")))
    if manifest_path.exists():
        (meta_dir / "manifest_sha1.txt").write_text(compute_sha1(manifest_path) + "\n", encoding="utf-8")
    else:
        (meta_dir / "manifest_sha1.txt").write_text("missing_manifest\n", encoding="utf-8")
    (meta_dir / "config_path.txt").write_text(str(cfg_path.resolve()) + "\n", encoding="utf-8")


def dump_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
