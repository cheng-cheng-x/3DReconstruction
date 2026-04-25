"""Config, path mapping, and directory layout for downstream RoI classification."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def map_project_path(p: Path) -> Path:
    """Map between local WSL path and remote HPC execution root."""
    s = str(p)
    local_root = "/home/cheeng/remote_Reconstruction"
    remote_root = "/export/home/bs2021/haocheng/3DReconstruction"
    if s.startswith(local_root):
        return Path(remote_root + s[len(local_root) :])
    if s.startswith(remote_root):
        return Path(local_root + s[len(remote_root) :])
    return Path(s)


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fi:
        return yaml.safe_load(fi)


def setup_logging(logs_dir: Path, name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        logs_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logs_dir / f"{name}.log", mode="a")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def resolve_pred_index_parquet(raw_path: str) -> Path:
    """Resolve pred_index path; if <RUN_ID> placeholder, pick newest pred_index_all.parquet."""
    s = str(raw_path)
    s = str(map_project_path(Path(s)))
    p = Path(s)
    if "<RUN_ID>" not in str(p):
        return p.expanduser().resolve()

    base = str(p).replace("<RUN_ID>/pred_index_all.parquet", "").replace("<RUN_ID>", "")
    base_p = Path(base).expanduser().resolve()
    if base_p.name != "model_pred_elc_irg":
        try:
            parts = list(p.parts)
            idx = parts.index("model_pred_elc_irg")
            base_p = Path(*parts[: idx + 1]).expanduser().resolve()
        except Exception:
            base_p = base_p

    if not base_p.is_dir():
        raise FileNotFoundError(f"cannot resolve <RUN_ID>: base dir not found: {base_p}")

    candidates: List[Path] = []
    for run_dir in sorted([d for d in base_p.iterdir() if d.is_dir()]):
        q = run_dir / "pred_index_all.parquet"
        if q.is_file():
            candidates.append(q)
    if not candidates:
        raise FileNotFoundError(f"no pred_index_all.parquet found under {base_p}")
    return max(candidates, key=lambda x: x.stat().st_mtime).resolve()


@dataclass
class Dirs:
    out_root: Path
    features: Path
    models: Path
    metrics: Path
    figs: Path
    meta: Path
    logs: Path

    @classmethod
    def make(cls, out_root: Path) -> "Dirs":
        out_root = out_root.resolve()
        features = out_root / "features"
        models = out_root / "models"
        metrics = out_root / "metrics"
        figs = out_root / "figs"
        meta = out_root / "meta"
        logs = out_root / "logs"
        for p in [out_root, features, models, metrics, figs, meta, logs]:
            p.mkdir(parents=True, exist_ok=True)
        return cls(
            out_root=out_root,
            features=features,
            models=models,
            metrics=metrics,
            figs=figs,
            meta=meta,
            logs=logs,
        )


def write_run_manifest(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def stable_shard_id(key: str, num_shards: int) -> int:
    h = hashlib.md5(str(key).encode("utf-8")).hexdigest()
    return int(h, 16) % int(max(num_shards, 1))
