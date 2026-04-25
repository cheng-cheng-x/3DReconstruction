from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_LOCAL_ROOT = Path("/home/cheeng/remote_Reconstruction")
PROJECT_REMOTE_ROOT = Path("/export/home/bs2021/haocheng/3DReconstruction")


def map_project_path(p: Path) -> Path:
    """Map between local-mounted and remote-real roots.

    This project is edited locally under /home/cheeng/remote_Reconstruction but
    executed remotely under /export/home/bs2021/haocheng/3DReconstruction.
    Keep configs stable and map at runtime.
    """
    s = str(p)
    if s.startswith(str(PROJECT_LOCAL_ROOT)):
        return Path(str(PROJECT_REMOTE_ROOT) + s[len(str(PROJECT_LOCAL_ROOT)) :]).expanduser().resolve()
    return p.expanduser().resolve()


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fi:
        return yaml.safe_load(fi)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def setup_logging(log_path: Path, name: str) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(log_path, mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


@dataclass
class Dirs:
    out_root: Path
    windows_root: Path
    windows_tiles: Path
    cellpose_masks: Path
    meta: Path
    logs: Path

    @classmethod
    def make(cls, out_root: Path) -> "Dirs":
        out_root = map_project_path(out_root).resolve()
        windows_root = out_root / "Windows"
        windows_tiles = windows_root / "tiles"
        cellpose_masks = out_root / "Cellpose" / "masks_npy"
        meta = out_root / "meta"
        logs = out_root / "logs"
        for p in [out_root, windows_root, windows_tiles, cellpose_masks, meta, logs]:
            p.mkdir(parents=True, exist_ok=True)
        return cls(
            out_root=out_root,
            windows_root=windows_root,
            windows_tiles=windows_tiles,
            cellpose_masks=cellpose_masks,
            meta=meta,
            logs=logs,
        )

