"""Filesystem / config helpers for BRACS N:C analysis."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


def map_project_path(p: Path) -> Path:
    """Map between local WSL path and remote HPC path.

    Local edit root:
      /home/cheeng/remote_Reconstruction
    Remote execution root:
      /export/home/bs2021/haocheng/3DReconstruction
    """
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


@dataclass
class Dirs:
    out_root: Path
    tables: Path
    figs: Path
    meta: Path
    logs: Path

    @classmethod
    def make(cls, out_root: Path) -> "Dirs":
        out_root = out_root.resolve()
        tables = out_root / "tables"
        figs = out_root / "figs"
        meta = out_root / "meta"
        logs = out_root / "logs"
        for p in [out_root, tables, figs, meta, logs]:
            p.mkdir(parents=True, exist_ok=True)
        return cls(out_root=out_root, tables=tables, figs=figs, meta=meta, logs=logs)

