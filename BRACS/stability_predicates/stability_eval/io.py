from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as fi:
        return yaml.safe_load(fi) or {}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def newest_file_by_mtime(paths: List[Path]) -> Path:
    if not paths:
        raise FileNotFoundError("no candidates")
    return max(paths, key=lambda p: p.stat().st_mtime)


def resolve_latest_run_file(*, base_dir: Path, filename: str) -> Path:
    """Pick newest <base_dir>/<run_id>/<filename> by mtime."""
    if not base_dir.is_dir():
        raise FileNotFoundError(f"base_dir not found: {base_dir}")
    candidates: List[Path] = []
    for d in [x for x in base_dir.iterdir() if x.is_dir()]:
        p = d / filename
        if p.is_file():
            candidates.append(p)
    if not candidates:
        raise FileNotFoundError(f"no {filename} found under {base_dir}")
    return newest_file_by_mtime(candidates).resolve()


def read_parquet_any(path: Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix != ".parquet":
        return pd.read_csv(p)
    return pd.read_parquet(p)


def ensure_cols(df: pd.DataFrame, cols: List[str], *, name: str) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"{name} missing columns: {miss}")

