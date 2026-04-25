from __future__ import annotations

from typing import Any, Dict

from .data import run_build_ellipsoid_zfix_data
from .predict import run_predict_ellipsoid_zfix
from .train import run_train_ellipsoid_zfix
from .visualize import run_visualize_ellipsoid_zfix_3d
from .visualize_nuccell import run_visualize_ellipsoid_zfix_3d_nucell

__all__ = [
    "run_build_ellipsoid_zfix_data",
    "run_train_ellipsoid_zfix",
    "run_predict_ellipsoid_zfix",
    "run_visualize_ellipsoid_zfix_3d",
    "run_visualize_ellipsoid_zfix_3d_nucell",
]


def run_build_ellipsoid_zfix_data_pipeline(cfg: Dict[str, Any], run_id: str, logger):
    return run_build_ellipsoid_zfix_data(cfg=cfg, run_id=run_id, logger=logger)


def run_train_ellipsoid_zfix_pipeline(cfg: Dict[str, Any], run_id: str, stage: str, logger):
    return run_train_ellipsoid_zfix(cfg=cfg, run_id=run_id, stage=stage, logger=logger)


def run_predict_ellipsoid_zfix_pipeline(cfg: Dict[str, Any], run_id: str, ckpt_path: str, logger):
    return run_predict_ellipsoid_zfix(cfg=cfg, run_id=run_id, ckpt_path=ckpt_path, logger=logger)


def run_visualize_ellipsoid_zfix_3d_pipeline(cfg: Dict[str, Any], run_id: str, limit: int, logger):
    return run_visualize_ellipsoid_zfix_3d(cfg=cfg, run_id=run_id, limit=limit, logger=logger)


def run_visualize_ellipsoid_zfix_3d_nucell_pipeline(cfg: Dict[str, Any], run_id: str, limit: int, logger):
    return run_visualize_ellipsoid_zfix_3d_nucell(cfg=cfg, run_id=run_id, limit=limit, logger=logger)
