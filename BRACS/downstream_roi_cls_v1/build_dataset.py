"""Alias for featurize stage (RoI feature parquet build)."""

from __future__ import annotations

from pathlib import Path

from .featurize import run_featurize


def main(cfg_path: Path, *, workers: int) -> int:
    run_featurize(cfg_path, workers=workers)
    return 0
