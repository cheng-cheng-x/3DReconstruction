"""Filesystem / config helpers for BRACS RoI preprocessing."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


LOGGER = logging.getLogger("bracs.roi_preprocess")


@dataclass
class Dirs:
    out_root: Path
    cellpose: Path
    masks_root: Path
    graph_root: Path
    samples_root: Path
    meta: Path
    logs: Path

    @classmethod
    def make(cls, out_root: Path) -> "Dirs":
        out_root = out_root.resolve()
        cellpose = out_root / "Cellpose"
        masks_root = cellpose / "masks_npy"
        graph_root = out_root / "Graph"
        samples_root = graph_root / "samples"
        meta = out_root / "meta"
        logs = out_root / "logs"
        for p in [out_root, cellpose, masks_root, graph_root, samples_root, meta, logs]:
            p.mkdir(parents=True, exist_ok=True)
        return cls(out_root, cellpose, masks_root, graph_root, samples_root, meta, logs)


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fi:
        return yaml.safe_load(fi)


def setup_logging(logs_dir: Path, name: str = "bracs.roi_preprocess") -> logging.Logger:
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


def split_from_path(p: str) -> Optional[str]:
    """Given an organized-dataset RoI path ``.../RoI/<split>/<class_dir>/<file>``,
    return the split ('train'/'val'/'test')."""
    parts = Path(p).parts
    try:
        idx = parts.index("RoI")
        return parts[idx + 1]
    except (ValueError, IndexError):
        return None


def class_dir_from_path(p: str) -> Optional[str]:
    parts = Path(p).parts
    try:
        idx = parts.index("RoI")
        return parts[idx + 2]
    except (ValueError, IndexError):
        return None


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)
