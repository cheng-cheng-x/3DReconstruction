from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .config import ensure_run_dirs, generate_run_id, load_yaml, set_seed, snapshot_run_meta
from .io.manifest_io import merge_patch_manifests
from .patchify.svs_sampler import patchify_svs
from .postprocess.cellpose_geometry import run_cellpose_geometry_viz
from .report.summary_writer import summarize_seg_runs, write_dataset_stats
from .segment.cellpose_runner import run_segment_nuclei
from .ellipsoid.pipeline import (
    run_build_ellipsoid_data,
    run_predict_ellipsoid,
    run_train_ellipsoid,
    run_visualize_ellipsoid_3d,
)
from .ellipsoid_zfix.pipeline import (
    run_build_ellipsoid_zfix_data,
    run_predict_ellipsoid_zfix,
    run_train_ellipsoid_zfix,
    run_visualize_ellipsoid_zfix_3d,
    run_visualize_ellipsoid_zfix_3d_nucell,
)
from .ellipsoid_zfix_split.pipeline import (
    run_build_ellipsoid_zfix_split_data,
    run_predict_ellipsoid_zfix_split,
    run_train_ellipsoid_zfix_split,
    run_visualize_ellipsoid_zfix_split_3d,
    run_visualize_ellipsoid_zfix_split_3d_nucell,
)
from .ellipsoid_z0_multihead_nuczsoft.pipeline import (
    run_build_ellipsoid_z0_multihead_nuczsoft_data,
    run_predict_ellipsoid_z0_multihead_nuczsoft,
    run_train_ellipsoid_z0_multihead_nuczsoft,
    run_visualize_ellipsoid_z0_multihead_nuczsoft_3d,
    run_visualize_ellipsoid_z0_multihead_nuczsoft_3d_nucell,
)
from .ellipsoid_z0_nuczspread.pipeline import (
    run_build_ellipsoid_z0_nuczspread_data,
    run_predict_ellipsoid_z0_nuczspread,
    run_train_ellipsoid_z0_nuczspread,
    run_visualize_ellipsoid_z0_nuczspread_3d,
    run_visualize_ellipsoid_z0_nuczspread_3d_nucell,
)
from .ellipsoid_local_packing.pipeline import (
    run_build_ellipsoid_local_packing_data,
    run_predict_ellipsoid_local_packing,
    run_train_ellipsoid_local_packing,
    run_visualize_ellipsoid_local_packing_3d,
    run_visualize_ellipsoid_local_packing_3d_nucell,
)
from .ellipsoid_local_packing_axis.pipeline import (
    run_build_ellipsoid_local_packing_axis_data,
    run_predict_ellipsoid_local_packing_axis,
    run_train_ellipsoid_local_packing_axis,
    run_visualize_ellipsoid_local_packing_axis_3d,
    run_visualize_ellipsoid_local_packing_axis_3d_nucell,
)
from .ellipsoid_local_packing_densityz.pipeline import (
    run_build_ellipsoid_local_packing_densityz_data,
    run_predict_ellipsoid_local_packing_densityz,
    run_train_ellipsoid_local_packing_densityz,
    run_visualize_ellipsoid_local_packing_densityz_3d,
    run_visualize_ellipsoid_local_packing_densityz_3d_nucell,
)
from .ellipsoid_local_packing_densityz_optuna.pipeline import (
    run_optuna_ellipsoid_local_packing_densityz,
    run_visualize_optuna_ellipsoid_local_packing_densityz,
)
from .ellipsoid_layer_continuation.pipeline import (
    run_build_ellipsoid_layer_continuation_data,
    run_predict_ellipsoid_layer_continuation,
    run_render_optuna_top_models_nucell_gallery,
    run_train_ellipsoid_layer_continuation,
    run_visualize_ellipsoid_layer_continuation_3d,
    run_visualize_ellipsoid_layer_continuation_3d_nucell,
)
from .ellipsoid_layer_continuation_optuna.pipeline import run_optuna_ellipsoid_layer_continuation
from .ellipsoid_layer_continuation_optuna_target.pipeline import run_optuna_ellipsoid_layer_continuation_target
from .elc_iso_radius_grow.pipeline import (
    run_build_elc_iso_radius_grow_data,
    run_build_elc_iso_radius_grow_lmdb,
    run_predict_elc_iso_radius_grow,
    run_render_optuna_top_models_nucell_gallery as run_render_optuna_top_models_nucell_gallery_iso_radius_grow,
    run_train_elc_iso_radius_grow,
    run_visualize_elc_iso_radius_grow_3d,
    run_visualize_elc_iso_radius_grow_3d_nucell,
    run_visualize_optuna_elc_iso_trial_nucell,
)
from .elc_iso_radius_grow.io import resolve_elc_iso_radius_grow_workspace
from .elc_iso_radius_grow_optuna_target.pipeline import run_optuna_elc_iso_radius_grow_target
from .starconvex.pipeline import run_build_starconvex_data, run_predict_starconvex, run_train_starconvex
from .starconvex.visualize import run_visualize_starconvex_3d


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"neural3drecon_v2_{log_path.stem}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def cmd_patchify_svs(args: argparse.Namespace) -> None:
    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    set_seed(int(cfg["seed"]))

    out_root = Path(str(cfg["patchify"]["output_root"]))
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"patchify_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logger(log_path)

    out = patchify_svs(cfg, logger)
    print(f"[patchify-svs] cancer={cfg['cancer_type']}")
    print(f"[patchify-svs] manifest={out['manifest_path']}")
    print(f"[patchify-svs] summary={out['summary_path']}")
    print(f"[patchify-svs] selected_patch_ids={out['selected_patch_ids']}")
    print(f"[patchify-svs] n_patches={out['n_patches']}")


def cmd_segment_nuclei(args: argparse.Namespace) -> None:
    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    set_seed(int(cfg["seed"]))

    cancer = str(cfg["cancer_type"]).upper()
    output_root = Path(str(cfg["output_root"]))
    run_id = args.run_id or generate_run_id(f"{cancer.lower()}_svsall_cpsam_seg_v2")
    dirs = ensure_run_dirs(output_root=output_root, cancer=cancer, run_id=run_id)

    logger = setup_logger(dirs.logs / "segment.log")
    snapshot_run_meta(cfg, cfg_path, dirs.meta)

    out = run_segment_nuclei(cfg=cfg, dirs=dirs, logger=logger)
    print(f"[segment-nuclei] cancer={cancer}")
    print(f"[segment-nuclei] run_id={run_id}")
    print(f"[segment-nuclei] nuclei_parquet={out['nuclei_parquet']}")
    print(f"[segment-nuclei] patch_index={out['patch_index_parquet']}")


def cmd_merge_manifest(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancers: List[str] = [c.upper() for c in cfg["multi"]["cancers"]]
    data_root = Path(str(cfg["multi"]["data_root"]))
    out_dir = Path(str(cfg["multi"]["output_meta_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_paths = [
        data_root / f"{c}_SVSALL_L0_20x1000" / "meta" / "patch_manifest.csv" for c in cancers
    ]
    merged = merge_patch_manifests(manifest_paths, out_dir / "patch_manifest_merged.parquet")

    rows = []
    for c, p in zip(cancers, manifest_paths):
        n_slides = int(pd.read_csv(p, usecols=["source_image"])["source_image"].nunique())
        n_patches = int((merged["cancer_type"] == c).sum())
        rows.append(
            {
                "cancer_type": c,
                "n_slides": n_slides,
                "n_patches": n_patches,
                "n_seg_failures": 0,
                "failure_rate": 0.0,
            }
        )
    write_dataset_stats(rows, out_dir / "dataset_stats.csv")
    print(f"[merge-manifest] merged={out_dir / 'patch_manifest_merged.parquet'}")
    print(f"[merge-manifest] stats={out_dir / 'dataset_stats.csv'}")


def cmd_summarize_seg(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancers: List[str] = [c.upper() for c in cfg["multi"]["cancers"]]
    result_root = Path(str(cfg["multi"]["result_root"]))
    out_dir = Path(str(cfg["multi"]["output_meta_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    seg_roots = []
    for c in cancers:
        cdir = result_root / c
        if not cdir.exists():
            continue
        runs = sorted([p for p in cdir.iterdir() if p.is_dir()])
        if not runs:
            continue
        seg_roots.append(runs[-1])

    summarize_seg_runs(seg_roots, out_dir / "seg_runs_summary.csv")

    # Update dataset stats with failure counts if present.
    stats_path = out_dir / "dataset_stats.csv"
    if stats_path.exists():
        ds = pd.read_csv(stats_path)
        seg = pd.read_csv(out_dir / "seg_runs_summary.csv") if (out_dir / "seg_runs_summary.csv").exists() else pd.DataFrame()
        if not seg.empty:
            fail_map: Dict[str, int] = {}
            for _, r in seg.iterrows():
                run_root = Path(str(r["run_root"]))
                cancer = run_root.parent.name.upper()
                fail_map[cancer] = int(r["n_failures"])
            ds["n_seg_failures"] = ds["cancer_type"].map(fail_map).fillna(0).astype(int)
            ds["failure_rate"] = ds.apply(
                lambda r: float(r["n_seg_failures"]) / max(float(r["n_patches"]), 1.0), axis=1
            )
            ds.to_csv(stats_path, index=False)

    print(f"[summarize-seg] summary={out_dir / 'seg_runs_summary.csv'}")
    print(f"[summarize-seg] dataset_stats={stats_path}")


def cmd_cellpose_geometry_viz(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    output_root = Path(str(cfg["output_root"]))
    run_id = args.run_id
    if run_id is None:
        cdir = output_root / cancer
        if not cdir.exists():
            raise FileNotFoundError(f"result dir not found: {cdir}")
        runs = sorted([p for p in cdir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {cdir}")
        run_id = runs[-1].name

    logger = setup_logger((output_root / cancer / run_id / "Logs" / "cellpose_geometry_viz.log"))
    out = run_cellpose_geometry_viz(
        cfg=cfg,
        run_id=run_id,
        limit=int(args.limit),
        logger=logger,
        workers=int(args.workers),
    )
    print(f"[cellpose-geometry-viz] cancer={cancer}")
    print(f"[cellpose-geometry-viz] run_id={out['run_id']}")
    print(f"[cellpose-geometry-viz] run_root={out['run_root']}")
    print(f"[cellpose-geometry-viz] tables_dir={out['tables_dir']}")
    print(f"[cellpose-geometry-viz] sheet_png={out['sheet_png']}")


def cmd_build_starconvex_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "starconvex_build.log")
    out = run_build_starconvex_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-starconvex-data] run_id={out['run_id']}")
    print(f"[build-starconvex-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-starconvex-data] index={out['index_path']}")


def cmd_train_starconvex(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"starconvex_train_{stage}.log")
    out = run_train_starconvex(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-starconvex] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-starconvex] ckpt={out['ckpt_path']}")
    print(f"[train-starconvex] elapsed_s={out['elapsed_s']}")


def cmd_predict_starconvex(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "StarConvex" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "starconvex_predict.log")
    out = run_predict_starconvex(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-starconvex] run_id={out['run_id']}")
    print(f"[predict-starconvex] out={out['out_parquet']}")
    print(f"[predict-starconvex] elapsed_s={out['elapsed_s']}")


def cmd_visualize_starconvex_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "starconvex_visualize_3d.log")
    out = run_visualize_starconvex_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-starconvex-3d] run_id={out['run_id']}")
    print(f"[visualize-starconvex-3d] output={out['visualizations_dir']}")
    print(f"[visualize-starconvex-3d] selected={out['selected_csv']}")
    print(f"[visualize-starconvex-3d] summary={out['summary_csv']}")
    print(f"[visualize-starconvex-3d] failures={out['failures_csv']}")


def cmd_build_ellipsoid_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_build.log")
    out = run_build_ellipsoid_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-data] index={out['index_path']}")


def cmd_train_ellipsoid(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"ellipsoid_train_{stage}.log")
    out = run_train_ellipsoid(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_predict.log")
    out = run_predict_ellipsoid(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid] run_id={out['run_id']}")
    print(f"[predict-ellipsoid] out={out['out_parquet']}")
    print(f"[predict-ellipsoid] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_visualize_3d.log")
    out = run_visualize_ellipsoid_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-3d] failures={out['failures_csv']}")


def cmd_build_ellipsoid_zfix_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_zfix_build.log")
    out = run_build_ellipsoid_zfix_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-zfix-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-zfix-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-zfix-data] index={out['index_path']}")
    print(f"[build-ellipsoid-zfix-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-ellipsoid-zfix-data] source={out.get('source')}")


def cmd_train_ellipsoid_zfix(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"ellipsoid_zfix_train_{stage}.log")
    out = run_train_ellipsoid_zfix(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid-zfix] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid-zfix] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid-zfix] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid_zfix(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid_ZFix" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_zfix_predict.log")
    out = run_predict_ellipsoid_zfix(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid-zfix] run_id={out['run_id']}")
    print(f"[predict-ellipsoid-zfix] out={out['out_parquet']}")
    print(f"[predict-ellipsoid-zfix] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_zfix_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_zfix_visualize_3d.log")
    out = run_visualize_ellipsoid_zfix_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-zfix-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-zfix-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-zfix-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-zfix-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-zfix-3d] failures={out['failures_csv']}")


def cmd_visualize_ellipsoid_zfix_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_zfix_visualize_3d_nucell.log")
    out = run_visualize_ellipsoid_zfix_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-zfix-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-zfix-3d-nucell] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-zfix-3d-nucell] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-zfix-3d-nucell] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-zfix-3d-nucell] failures={out['failures_csv']}")


def cmd_build_ellipsoid_zfix_split_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_zfix_split_build.log")
    out = run_build_ellipsoid_zfix_split_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-zfix-split-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-zfix-split-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-zfix-split-data] index={out['index_path']}")
    print(f"[build-ellipsoid-zfix-split-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-ellipsoid-zfix-split-data] source={out.get('source')}")


def cmd_train_ellipsoid_zfix_split(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"ellipsoid_zfix_split_train_{stage}.log")
    out = run_train_ellipsoid_zfix_split(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid-zfix-split] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid-zfix-split] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid-zfix-split] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid_zfix_split(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid_ZFix_Split" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_zfix_split_predict.log")
    out = run_predict_ellipsoid_zfix_split(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid-zfix-split] run_id={out['run_id']}")
    print(f"[predict-ellipsoid-zfix-split] out={out['out_parquet']}")
    print(f"[predict-ellipsoid-zfix-split] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_zfix_split_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_zfix_split_visualize_3d.log")
    out = run_visualize_ellipsoid_zfix_split_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-zfix-split-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-zfix-split-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-zfix-split-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-zfix-split-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-zfix-split-3d] failures={out['failures_csv']}")


def cmd_visualize_ellipsoid_zfix_split_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_zfix_split_visualize_3d_nucell.log")
    out = run_visualize_ellipsoid_zfix_split_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-zfix-split-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-zfix-split-3d-nucell] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-zfix-split-3d-nucell] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-zfix-split-3d-nucell] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-zfix-split-3d-nucell] failures={out['failures_csv']}")


def cmd_build_ellipsoid_z0_multihead_nuczsoft_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_z0_multihead_nuczsoft_build.log")
    out = run_build_ellipsoid_z0_multihead_nuczsoft_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-z0-multihead-nuczsoft-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-z0-multihead-nuczsoft-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-z0-multihead-nuczsoft-data] index={out['index_path']}")
    print(f"[build-ellipsoid-z0-multihead-nuczsoft-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-ellipsoid-z0-multihead-nuczsoft-data] source={out.get('source')}")


def cmd_train_ellipsoid_z0_multihead_nuczsoft(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"ellipsoid_z0_multihead_nuczsoft_train_{stage}.log")
    out = run_train_ellipsoid_z0_multihead_nuczsoft(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid-z0-multihead-nuczsoft] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid-z0-multihead-nuczsoft] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid-z0-multihead-nuczsoft] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid_z0_multihead_nuczsoft(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid_Z0_MultiHead_NucZSoft" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_z0_multihead_nuczsoft_predict.log")
    out = run_predict_ellipsoid_z0_multihead_nuczsoft(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid-z0-multihead-nuczsoft] run_id={out['run_id']}")
    print(f"[predict-ellipsoid-z0-multihead-nuczsoft] out={out['out_parquet']}")
    print(f"[predict-ellipsoid-z0-multihead-nuczsoft] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_z0_multihead_nuczsoft_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_z0_multihead_nuczsoft_visualize_3d.log")
    out = run_visualize_ellipsoid_z0_multihead_nuczsoft_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d] failures={out['failures_csv']}")


def cmd_visualize_ellipsoid_z0_multihead_nuczsoft_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_z0_multihead_nuczsoft_visualize_3d_nucell.log")
    out = run_visualize_ellipsoid_z0_multihead_nuczsoft_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d-nucell] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d-nucell] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d-nucell] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-z0-multihead-nuczsoft-3d-nucell] failures={out['failures_csv']}")


def cmd_build_ellipsoid_z0_nuczspread_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_z0_nuczspread_build.log")
    out = run_build_ellipsoid_z0_nuczspread_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-z0-nuczspread-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-z0-nuczspread-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-z0-nuczspread-data] index={out['index_path']}")
    print(f"[build-ellipsoid-z0-nuczspread-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-ellipsoid-z0-nuczspread-data] source={out.get('source')}")


def cmd_train_ellipsoid_z0_nuczspread(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"ellipsoid_z0_nuczspread_train_{stage}.log")
    out = run_train_ellipsoid_z0_nuczspread(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid-z0-nuczspread] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid-z0-nuczspread] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid-z0-nuczspread] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid_z0_nuczspread(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid_Z0_NucZSpread" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_z0_nuczspread_predict.log")
    out = run_predict_ellipsoid_z0_nuczspread(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid-z0-nuczspread] run_id={out['run_id']}")
    print(f"[predict-ellipsoid-z0-nuczspread] out={out['out_parquet']}")
    print(f"[predict-ellipsoid-z0-nuczspread] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_z0_nuczspread_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_z0_nuczspread_visualize_3d.log")
    out = run_visualize_ellipsoid_z0_nuczspread_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-z0-nuczspread-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-z0-nuczspread-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-z0-nuczspread-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-z0-nuczspread-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-z0-nuczspread-3d] failures={out['failures_csv']}")


def cmd_visualize_ellipsoid_z0_nuczspread_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_z0_nuczspread_visualize_3d_nucell.log")
    out = run_visualize_ellipsoid_z0_nuczspread_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-z0-nuczspread-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-z0-nuczspread-3d-nucell] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-z0-nuczspread-3d-nucell] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-z0-nuczspread-3d-nucell] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-z0-nuczspread-3d-nucell] failures={out['failures_csv']}")


def cmd_build_ellipsoid_local_packing_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_build.log")
    out = run_build_ellipsoid_local_packing_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-local-packing-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-local-packing-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-local-packing-data] index={out['index_path']}")
    print(f"[build-ellipsoid-local-packing-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-ellipsoid-local-packing-data] source={out.get('source')}")


def cmd_train_ellipsoid_local_packing(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"ellipsoid_local_packing_train_{stage}.log")
    out = run_train_ellipsoid_local_packing(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid-local-packing] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid-local-packing] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid-local-packing] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid_local_packing(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid_Local_Packing" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_predict.log")
    out = run_predict_ellipsoid_local_packing(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid-local-packing] run_id={out['run_id']}")
    print(f"[predict-ellipsoid-local-packing] out={out['out_parquet']}")
    print(f"[predict-ellipsoid-local-packing] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_local_packing_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_visualize_3d.log")
    out = run_visualize_ellipsoid_local_packing_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-local-packing-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-local-packing-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-local-packing-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-local-packing-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-local-packing-3d] failures={out['failures_csv']}")


def cmd_visualize_ellipsoid_local_packing_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_visualize_3d_nucell.log")
    out = run_visualize_ellipsoid_local_packing_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-local-packing-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-local-packing-3d-nucell] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-local-packing-3d-nucell] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-local-packing-3d-nucell] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-local-packing-3d-nucell] failures={out['failures_csv']}")


def cmd_build_ellipsoid_local_packing_axis_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_axis_build.log")
    out = run_build_ellipsoid_local_packing_axis_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-local-packing-axis-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-local-packing-axis-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-local-packing-axis-data] index={out['index_path']}")
    print(f"[build-ellipsoid-local-packing-axis-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-ellipsoid-local-packing-axis-data] source={out.get('source')}")


def cmd_train_ellipsoid_local_packing_axis(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"ellipsoid_local_packing_axis_train_{stage}.log")
    out = run_train_ellipsoid_local_packing_axis(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid-local-packing-axis] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid-local-packing-axis] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid-local-packing-axis] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid_local_packing_axis(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid_Local_Packing_Axis" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_axis_predict.log")
    out = run_predict_ellipsoid_local_packing_axis(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid-local-packing-axis] run_id={out['run_id']}")
    print(f"[predict-ellipsoid-local-packing-axis] out={out['out_parquet']}")
    print(f"[predict-ellipsoid-local-packing-axis] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_local_packing_axis_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_axis_visualize_3d.log")
    out = run_visualize_ellipsoid_local_packing_axis_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-local-packing-axis-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-local-packing-axis-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-local-packing-axis-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-local-packing-axis-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-local-packing-axis-3d] failures={out['failures_csv']}")


def cmd_visualize_ellipsoid_local_packing_axis_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_axis_visualize_3d_nucell.log")
    out = run_visualize_ellipsoid_local_packing_axis_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-local-packing-axis-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-local-packing-axis-3d-nucell] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-local-packing-axis-3d-nucell] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-local-packing-axis-3d-nucell] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-local-packing-axis-3d-nucell] failures={out['failures_csv']}")


def cmd_build_ellipsoid_local_packing_densityz_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_densityz_build.log")
    out = run_build_ellipsoid_local_packing_densityz_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-local-packing-densityz-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-local-packing-densityz-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-local-packing-densityz-data] index={out['index_path']}")
    print(f"[build-ellipsoid-local-packing-densityz-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-ellipsoid-local-packing-densityz-data] source={out.get('source')}")


def cmd_train_ellipsoid_local_packing_densityz(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    logger = setup_logger(out_root / run_id / "Logs" / f"ellipsoid_local_packing_densityz_train_{stage}.log")
    out = run_train_ellipsoid_local_packing_densityz(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid-local-packing-densityz] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid-local-packing-densityz] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid-local-packing-densityz] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid_local_packing_densityz(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid_Local_Packing_DensityZ" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_densityz_predict.log")
    out = run_predict_ellipsoid_local_packing_densityz(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid-local-packing-densityz] run_id={out['run_id']}")
    print(f"[predict-ellipsoid-local-packing-densityz] out={out['out_parquet']}")
    print(f"[predict-ellipsoid-local-packing-densityz] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_local_packing_densityz_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_densityz_visualize_3d.log")
    out = run_visualize_ellipsoid_local_packing_densityz_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-local-packing-densityz-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-local-packing-densityz-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-local-packing-densityz-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-local-packing-densityz-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-local-packing-densityz-3d] failures={out['failures_csv']}")


def cmd_visualize_ellipsoid_local_packing_densityz_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_densityz_visualize_3d_nucell.log")
    out = run_visualize_ellipsoid_local_packing_densityz_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-local-packing-densityz-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-local-packing-densityz-3d-nucell] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-local-packing-densityz-3d-nucell] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-local-packing-densityz-3d-nucell] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-local-packing-densityz-3d-nucell] failures={out['failures_csv']}")


def cmd_build_ellipsoid_layer_continuation_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_layer_continuation_build.log")
    out = run_build_ellipsoid_layer_continuation_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-ellipsoid-layer-continuation-data] run_id={out['run_id']}")
    print(f"[build-ellipsoid-layer-continuation-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-ellipsoid-layer-continuation-data] index={out['index_path']}")
    print(f"[build-ellipsoid-layer-continuation-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-ellipsoid-layer-continuation-data] source={out.get('source')}")


def cmd_train_ellipsoid_layer_continuation(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    log_name = str(os.environ.get("ELC_TRAIN_LOG_NAME", "") or "").strip()
    if not log_name:
        log_name = f"ellipsoid_layer_continuation_train_{stage}.log"
    logger = setup_logger(out_root / run_id / "Logs" / log_name)
    out = run_train_ellipsoid_layer_continuation(cfg=cfg, run_id=run_id, stage=stage, logger=logger)
    print(f"[train-ellipsoid-layer-continuation] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-ellipsoid-layer-continuation] ckpt={out['ckpt_path']}")
    print(f"[train-ellipsoid-layer-continuation] elapsed_s={out['elapsed_s']}")


def cmd_predict_ellipsoid_layer_continuation(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        ckpt_dir = out_root / run_id / "Ellipsoid_Layer_Continuation" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_layer_continuation_predict.log")
    out = run_predict_ellipsoid_layer_continuation(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-ellipsoid-layer-continuation] run_id={out['run_id']}")
    print(f"[predict-ellipsoid-layer-continuation] out={out['out_parquet']}")
    print(f"[predict-ellipsoid-layer-continuation] elapsed_s={out['elapsed_s']}")


def cmd_visualize_ellipsoid_layer_continuation_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_layer_continuation_visualize_3d.log")
    out = run_visualize_ellipsoid_layer_continuation_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-layer-continuation-3d] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-layer-continuation-3d] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-layer-continuation-3d] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-layer-continuation-3d] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-layer-continuation-3d] failures={out['failures_csv']}")


def cmd_visualize_ellipsoid_layer_continuation_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_layer_continuation_visualize_3d_nucell.log")
    out = run_visualize_ellipsoid_layer_continuation_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-ellipsoid-layer-continuation-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-ellipsoid-layer-continuation-3d-nucell] output={out['visualizations_dir']}")
    print(f"[visualize-ellipsoid-layer-continuation-3d-nucell] selected={out['selected_csv']}")
    print(f"[visualize-ellipsoid-layer-continuation-3d-nucell] summary={out['summary_csv']}")
    print(f"[visualize-ellipsoid-layer-continuation-3d-nucell] failures={out['failures_csv']}")


def cmd_optuna_ellipsoid_layer_continuation(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_layer_continuation_optuna.log")
    out = run_optuna_ellipsoid_layer_continuation(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[optuna-ellipsoid-layer-continuation] run_id={out['run_id']}")
    print(f"[optuna-ellipsoid-layer-continuation] study_name={out['study_name']}")
    print(f"[optuna-ellipsoid-layer-continuation] objective_mode={out['objective_mode']}")
    print(f"[optuna-ellipsoid-layer-continuation] n_trials_total={out['n_trials_total']}")
    bv = out.get("best_value")
    print(
        f"[optuna-ellipsoid-layer-continuation] best_trial={out['best_trial_number']} value={bv if bv is not None else 'n/a'}"
    )
    print(f"[optuna-ellipsoid-layer-continuation] storage={out['storage_path']}")
    print(f"[optuna-ellipsoid-layer-continuation] study_loader={out['study_loader_json']}")
    print(f"[optuna-ellipsoid-layer-continuation] top_models_dir={out['top_models_dir']}")
    print(f"[optuna-ellipsoid-layer-continuation] trial_metrics_csv={out['trial_metrics_csv']}")


def cmd_optuna_ellipsoid_layer_continuation_target(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_layer_continuation_optuna_target.log")
    out = run_optuna_ellipsoid_layer_continuation_target(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[optuna-ellipsoid-layer-continuation-target] run_id={out['run_id']}")
    print(f"[optuna-ellipsoid-layer-continuation-target] study_name={out['study_name']}")
    print(f"[optuna-ellipsoid-layer-continuation-target] objective_mode={out['objective_mode']}")
    print(f"[optuna-ellipsoid-layer-continuation-target] n_trials_total={out['n_trials_total']}")
    bv = out.get("best_value")
    print(
        f"[optuna-ellipsoid-layer-continuation-target] best_trial={out['best_trial_number']} value={bv if bv is not None else 'n/a'}"
    )
    print(f"[optuna-ellipsoid-layer-continuation-target] storage={out['storage_path']}")
    print(f"[optuna-ellipsoid-layer-continuation-target] study_loader={out['study_loader_json']}")
    print(f"[optuna-ellipsoid-layer-continuation-target] top_models_dir={out['top_models_dir']}")
    print(f"[optuna-ellipsoid-layer-continuation-target] trial_metrics_csv={out['trial_metrics_csv']}")


def cmd_render_optuna_top_models_nucell_gallery(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    set_seed(int(cfg["seed"]))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        raise RuntimeError("--run-id is required (base Ellipsoid_Layer_Continuation run with built Data)")
    exp = str(args.optuna_experiment_name or "").strip() or "sval_contain_iso_sep"
    if args.top_models_dir:
        top_models_dir = Path(args.top_models_dir)
    else:
        top_models_dir = out_root / run_id / "Ellipsoid_Layer_Continuation_Optuna" / exp / "Top_Models"
    logger = setup_logger(out_root / run_id / "Logs" / "elc_optuna_top_nucell_gallery.log")
    out = run_render_optuna_top_models_nucell_gallery(
        cfg=cfg,
        base_run_id=run_id,
        top_models_dir=top_models_dir,
        limit_per_model=int(args.limit),
        logger=logger,
        bundle_dir_name=str(args.render_bundle_name),
    )
    print(f"[render-optuna-top-models-nucell-gallery] base_run_id={out['base_run_id']}")
    print(f"[render-optuna-top-models-nucell-gallery] top_models_dir={out['top_models_dir']}")
    print(f"[render-optuna-top-models-nucell-gallery] render_bundle_dir={out['render_bundle_dir']}")
    print(f"[render-optuna-top-models-nucell-gallery] n_models={out['n_models']}")
    print(f"[render-optuna-top-models-nucell-gallery] limit_per_model={out['limit_per_model']}")
    print(f"[render-optuna-top-models-nucell-gallery] gallery_html={out['gallery_html']}")
    print(f"[render-optuna-top-models-nucell-gallery] elapsed_s={out['elapsed_s']}")


def cmd_build_elc_iso_radius_grow_data(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "elc_iso_radius_grow_build.log")
    out = run_build_elc_iso_radius_grow_data(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[build-elc-iso-radius-grow-data] run_id={out['run_id']}")
    print(f"[build-elc-iso-radius-grow-data] success={out['n_success']} failed={out['n_failed']}")
    print(f"[build-elc-iso-radius-grow-data] index={out['index_path']}")
    print(f"[build-elc-iso-radius-grow-data] skipped_build={out.get('skipped_build')}")
    print(f"[build-elc-iso-radius-grow-data] source={out.get('source')}")


def cmd_train_elc_iso_radius_grow(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    stage = str(args.stage).lower()
    log_name = str(os.environ.get("ELC_IRG_TRAIN_LOG_NAME", "") or "").strip()
    if not log_name:
        log_name = f"elc_iso_radius_grow_train_{stage}.log"
    logger = setup_logger(out_root / run_id / "Logs" / log_name)
    ws = (getattr(args, "warm_start_ckpt", None) or os.environ.get("ELC_IRG_WARM_START_CKPT", "") or "").strip() or None
    out = run_train_elc_iso_radius_grow(cfg=cfg, run_id=run_id, stage=stage, logger=logger, warm_start_ckpt=ws)
    print(f"[train-elc-iso-radius-grow] run_id={out['run_id']} stage={out['stage']}")
    print(f"[train-elc-iso-radius-grow] ckpt={out['ckpt_path']}")
    print(f"[train-elc-iso-radius-grow] elapsed_s={out['elapsed_s']}")


def cmd_predict_elc_iso_radius_grow(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    if args.ckpt is None:
        workspace = resolve_elc_iso_radius_grow_workspace(cfg, run_id)
        ckpt_dir = workspace / "Ellipsoid_Layer_Continuation_IsoRadiusGrow" / "Checkpoints"
        ckpts = sorted([p for p in ckpt_dir.glob("*.pt")], key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise RuntimeError(f"no checkpoint under {ckpt_dir}")
        ckpt = ckpts[-1]
    else:
        ckpt = Path(args.ckpt)
    logger = setup_logger(out_root / run_id / "Logs" / "elc_iso_radius_grow_predict.log")
    out = run_predict_elc_iso_radius_grow(cfg=cfg, run_id=run_id, ckpt_path=str(ckpt), logger=logger)
    print(f"[predict-elc-iso-radius-grow] run_id={out['run_id']}")
    print(f"[predict-elc-iso-radius-grow] out={out['out_parquet']}")
    print(f"[predict-elc-iso-radius-grow] elapsed_s={out['elapsed_s']}")


def cmd_visualize_elc_iso_radius_grow_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "elc_iso_radius_grow_visualize_3d.log")
    out = run_visualize_elc_iso_radius_grow_3d(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-elc-iso-radius-grow-3d] run_id={out['run_id']}")
    print(f"[visualize-elc-iso-radius-grow-3d] output={out['visualizations_dir']}")


def cmd_visualize_elc_iso_radius_grow_3d_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "elc_iso_radius_grow_visualize_3d_nucell.log")
    out = run_visualize_elc_iso_radius_grow_3d_nucell(cfg=cfg, run_id=run_id, limit=int(args.limit), logger=logger)
    print(f"[visualize-elc-iso-radius-grow-3d-nucell] run_id={out['run_id']}")
    print(f"[visualize-elc-iso-radius-grow-3d-nucell] output={out['visualizations_dir']}")


def cmd_build_elc_iso_radius_grow_lmdb(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name

    ocfg = cfg.get("elc_iso_radius_grow_optuna_target", {}) or {}
    default_bundle = "optuna_fixed_subset"
    default_subset_size = int(ocfg.get("fixed_train_subset_size", 4000) or 4000)
    default_subset_seed = int(
        ocfg.get("fixed_train_subset_seed", ocfg.get("seed", cfg.get("seed", 42))) or 42
    )

    bundle_name = str(args.bundle_name or default_bundle)
    subset_size = int(args.subset_size if args.subset_size is not None else default_subset_size)
    subset_seed = int(args.subset_seed if args.subset_seed is not None else default_subset_seed)
    include_val = bool(args.include_val)

    logger = setup_logger(
        out_root / run_id / "Logs" / f"elc_iso_radius_grow_lmdb_build_{bundle_name}.log"
    )
    out = run_build_elc_iso_radius_grow_lmdb(
        cfg=cfg,
        run_id=run_id,
        logger=logger,
        bundle_name=bundle_name,
        subset_size=subset_size,
        subset_seed=subset_seed,
        include_val=include_val,
    )
    print(f"[build-elc-iso-radius-grow-lmdb] run_id={run_id}")
    print(f"[build-elc-iso-radius-grow-lmdb] bundle_name={out['bundle_name']}")
    print(f"[build-elc-iso-radius-grow-lmdb] env_path={out['env_path']}")
    print(f"[build-elc-iso-radius-grow-lmdb] n_train={out['n_train']} n_val={out['n_val']}")
    print(
        f"[build-elc-iso-radius-grow-lmdb] subset_size={out['subset_size']} subset_seed={out['subset_seed']}"
    )
    print(f"[build-elc-iso-radius-grow-lmdb] info_json={out['info_json']}")
    print(f"[build-elc-iso-radius-grow-lmdb] elapsed_s={out['elapsed_s']}")


def cmd_optuna_elc_iso_radius_grow_target(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    log_name = str(os.environ.get("ELC_IRG_OPTUNA_TARGET_LOG_NAME", "") or "").strip()
    if not log_name:
        log_name = "elc_iso_radius_grow_optuna_target.log"
    logger = setup_logger(out_root / run_id / "Logs" / log_name)
    out = run_optuna_elc_iso_radius_grow_target(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[optuna-elc-iso-radius-grow-target] run_id={out['run_id']}")
    print(f"[optuna-elc-iso-radius-grow-target] study_name={out['study_name']}")
    print(f"[optuna-elc-iso-radius-grow-target] objective_mode={out['objective_mode']}")
    print(f"[optuna-elc-iso-radius-grow-target] n_trials_total={out['n_trials_total']}")
    bv = out.get("best_value")
    print(
        f"[optuna-elc-iso-radius-grow-target] best_trial={out['best_trial_number']} value={bv if bv is not None else 'n/a'}"
    )
    print(f"[optuna-elc-iso-radius-grow-target] storage={out['storage_path']}")
    print(f"[optuna-elc-iso-radius-grow-target] study_loader={out['study_loader_json']}")
    print(f"[optuna-elc-iso-radius-grow-target] top_models_dir={out['top_models_dir']}")
    print(f"[optuna-elc-iso-radius-grow-target] trial_metrics_csv={out['trial_metrics_csv']}")


def cmd_visualize_optuna_elc_iso_trial_nucell(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    ckpt = Path(str(args.ckpt)).expanduser()
    exp = str(args.optuna_experiment_name or "").strip() or "sval_target_huber"
    _vs = getattr(args, "viz_subdir", None)
    sub = str(_vs).strip() if _vs is not None and str(_vs).strip() else None
    log_stem = ckpt.stem or "trial"
    logger = setup_logger(out_root / run_id / "Logs" / f"elc_iso_optuna_trial_nucell_{log_stem}.log")
    out = run_visualize_optuna_elc_iso_trial_nucell(
        cfg=cfg,
        base_run_id=run_id,
        ckpt_path=ckpt,
        experiment_name=exp,
        viz_subdir=sub if sub else None,
        limit=int(args.limit),
        logger=logger,
    )
    print(f"[visualize-optuna-elc-iso-trial-nucell] base_run_id={out['base_run_id']}")
    print(f"[visualize-optuna-elc-iso-trial-nucell] ckpt_path={out['ckpt_path']}")
    print(f"[visualize-optuna-elc-iso-trial-nucell] sub_root={out['sub_root']}")
    print(f"[visualize-optuna-elc-iso-trial-nucell] visualizations_dir={out['visualizations_dir']}")


def cmd_render_optuna_elc_iso_radius_grow_top_models_nucell_gallery(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    set_seed(int(cfg["seed"]))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        raise RuntimeError("--run-id is required (base run with built Ellipsoid_Layer_Continuation_IsoRadiusGrow/Data)")
    exp = str(args.optuna_experiment_name or "").strip() or "sval_target_huber"
    if args.top_models_dir:
        top_models_dir = Path(args.top_models_dir)
    else:
        top_models_dir = out_root / run_id / "Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target" / exp / "Top_Models"
    logger = setup_logger(out_root / run_id / "Logs" / "elc_iso_radius_grow_optuna_top_nucell_gallery.log")
    out = run_render_optuna_top_models_nucell_gallery_iso_radius_grow(
        cfg=cfg,
        base_run_id=run_id,
        top_models_dir=top_models_dir,
        limit_per_model=int(args.limit),
        logger=logger,
        bundle_dir_name=str(args.render_bundle_name),
    )
    print(f"[render-optuna-elc-iso-radius-grow-top-models-nucell-gallery] base_run_id={out['base_run_id']}")
    print(f"[render-optuna-elc-iso-radius-grow-top-models-nucell-gallery] top_models_dir={out['top_models_dir']}")
    print(f"[render-optuna-elc-iso-radius-grow-top-models-nucell-gallery] render_bundle_dir={out['render_bundle_dir']}")
    print(f"[render-optuna-elc-iso-radius-grow-top-models-nucell-gallery] n_models={out['n_models']}")
    print(f"[render-optuna-elc-iso-radius-grow-top-models-nucell-gallery] limit_per_model={out['limit_per_model']}")
    print(f"[render-optuna-elc-iso-radius-grow-top-models-nucell-gallery] gallery_html={out['gallery_html']}")
    print(f"[render-optuna-elc-iso-radius-grow-top-models-nucell-gallery] elapsed_s={out['elapsed_s']}")


def cmd_optuna_ellipsoid_local_packing_densityz(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_densityz_optuna.log")
    out = run_optuna_ellipsoid_local_packing_densityz(cfg=cfg, run_id=run_id, logger=logger)
    print(f"[optuna-ellipsoid-local-packing-densityz] run_id={out['run_id']}")
    print(f"[optuna-ellipsoid-local-packing-densityz] study_name={out['study_name']}")
    print(f"[optuna-ellipsoid-local-packing-densityz] n_trials_total={out['n_trials_total']}")
    print(f"[optuna-ellipsoid-local-packing-densityz] best_trial={out['best_trial_number']} value={out['best_value']:.6f}")
    print(f"[optuna-ellipsoid-local-packing-densityz] storage={out['storage_path']}")
    print(f"[optuna-ellipsoid-local-packing-densityz] trial_metrics_csv={out['trial_metrics_csv']}")


def cmd_visualize_optuna_ellipsoid_local_packing_densityz(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    cancer = str(cfg["cancer_type"]).upper()
    out_root = Path(str(cfg["output_root"])) / cancer
    run_id = args.run_id
    if run_id is None:
        runs = sorted([p for p in out_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not runs:
            raise RuntimeError(f"no run dirs under {out_root}")
        run_id = runs[-1].name
    logger = setup_logger(out_root / run_id / "Logs" / "ellipsoid_local_packing_densityz_optuna_visualize.log")
    out = run_visualize_optuna_ellipsoid_local_packing_densityz(
        cfg=cfg,
        run_id=run_id,
        experiment_name=args.experiment_name,
        logger=logger,
    )
    print(f"[visualize-optuna-ellipsoid-local-packing-densityz] run_id={out['run_id']}")
    print(f"[visualize-optuna-ellipsoid-local-packing-densityz] experiments={','.join(out['experiments'])}")
    print(f"[visualize-optuna-ellipsoid-local-packing-densityz] compare_csv={out['compare_csv']}")
    print(f"[visualize-optuna-ellipsoid-local-packing-densityz] failures_csv={out['failures_csv']}")
    print(f"[visualize-optuna-ellipsoid-local-packing-densityz] elapsed_s={out['elapsed_s']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Neural3DRecon V2 CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_patch = sub.add_parser("patchify-svs", help="Sample 1000x1000 tissue-rich patches from SVS")
    p_patch.add_argument("--config", required=True)
    p_patch.set_defaults(func=cmd_patchify_svs)

    p_seg = sub.add_parser("segment-nuclei", help="Run Cellpose segmentation and export parquet+npy")
    p_seg.add_argument("--config", required=True)
    p_seg.add_argument("--run-id", default=None)
    p_seg.set_defaults(func=cmd_segment_nuclei)

    p_merge = sub.add_parser("merge-manifest", help="Merge per-cancer patch_manifest into one parquet index")
    p_merge.add_argument("--config", required=True)
    p_merge.set_defaults(func=cmd_merge_manifest)

    p_sum = sub.add_parser("summarize-seg", help="Summarize latest segmentation runs")
    p_sum.add_argument("--config", required=True)
    p_sum.set_defaults(func=cmd_summarize_seg)

    p_geom = sub.add_parser(
        "cellpose-geometry-viz",
        help="Estimate nucleus geometry within cell masks and render 20-patch triplet visualizations",
    )
    p_geom.add_argument("--config", required=True)
    p_geom.add_argument("--run-id", default=None)
    p_geom.add_argument("--limit", type=int, default=20)
    p_geom.add_argument("--workers", type=int, default=12)
    p_geom.set_defaults(func=cmd_cellpose_geometry_viz)

    p_sc_build = sub.add_parser("build-starconvex-data", help="Build star-convex training data from masks")
    p_sc_build.add_argument("--config", required=True)
    p_sc_build.add_argument("--run-id", default=None)
    p_sc_build.set_defaults(func=cmd_build_starconvex_data)

    p_sc_train = sub.add_parser("train-starconvex", help="Train star-convex edge-conditioned MPNN")
    p_sc_train.add_argument("--config", required=True)
    p_sc_train.add_argument("--run-id", default=None)
    p_sc_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_sc_train.set_defaults(func=cmd_train_starconvex)

    p_sc_pred = sub.add_parser("predict-starconvex", help="Predict star-convex parameters with a trained checkpoint")
    p_sc_pred.add_argument("--config", required=True)
    p_sc_pred.add_argument("--run-id", default=None)
    p_sc_pred.add_argument("--ckpt", default=None)
    p_sc_pred.set_defaults(func=cmd_predict_starconvex)

    p_sc_viz = sub.add_parser("visualize-starconvex-3d", help="Render 20 smoke patches to raw/overlay/3D html panels")
    p_sc_viz.add_argument("--config", required=True)
    p_sc_viz.add_argument("--run-id", default=None)
    p_sc_viz.add_argument("--limit", type=int, default=20)
    p_sc_viz.set_defaults(func=cmd_visualize_starconvex_3d)

    p_el_build = sub.add_parser("build-ellipsoid-data", help="Build ellipsoid training data from masks")
    p_el_build.add_argument("--config", required=True)
    p_el_build.add_argument("--run-id", default=None)
    p_el_build.set_defaults(func=cmd_build_ellipsoid_data)

    p_el_train = sub.add_parser("train-ellipsoid", help="Train ellipsoid edge-conditioned MPNN")
    p_el_train.add_argument("--config", required=True)
    p_el_train.add_argument("--run-id", default=None)
    p_el_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_el_train.set_defaults(func=cmd_train_ellipsoid)

    p_el_pred = sub.add_parser("predict-ellipsoid", help="Predict ellipsoid parameters with a trained checkpoint")
    p_el_pred.add_argument("--config", required=True)
    p_el_pred.add_argument("--run-id", default=None)
    p_el_pred.add_argument("--ckpt", default=None)
    p_el_pred.set_defaults(func=cmd_predict_ellipsoid)

    p_el_viz = sub.add_parser("visualize-ellipsoid-3d", help="Render 20 smoke patches to raw/overlay/3D html panels")
    p_el_viz.add_argument("--config", required=True)
    p_el_viz.add_argument("--run-id", default=None)
    p_el_viz.add_argument("--limit", type=int, default=20)
    p_el_viz.set_defaults(func=cmd_visualize_ellipsoid_3d)

    p_zf_build = sub.add_parser("build-ellipsoid-zfix-data", help="Build Ellipsoid_ZFix data with reuse/copy policy")
    p_zf_build.add_argument("--config", required=True)
    p_zf_build.add_argument("--run-id", default=None)
    p_zf_build.set_defaults(func=cmd_build_ellipsoid_zfix_data)

    p_zf_train = sub.add_parser("train-ellipsoid-zfix", help="Train Ellipsoid_ZFix (contain3d+ncr+pair+shift)")
    p_zf_train.add_argument("--config", required=True)
    p_zf_train.add_argument("--run-id", default=None)
    p_zf_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_zf_train.set_defaults(func=cmd_train_ellipsoid_zfix)

    p_zf_pred = sub.add_parser("predict-ellipsoid-zfix", help="Predict Ellipsoid_ZFix parameters with a trained checkpoint")
    p_zf_pred.add_argument("--config", required=True)
    p_zf_pred.add_argument("--run-id", default=None)
    p_zf_pred.add_argument("--ckpt", default=None)
    p_zf_pred.set_defaults(func=cmd_predict_ellipsoid_zfix)

    p_zf_viz = sub.add_parser("visualize-ellipsoid-zfix-3d", help="Render 20 smoke patches for Ellipsoid_ZFix")
    p_zf_viz.add_argument("--config", required=True)
    p_zf_viz.add_argument("--run-id", default=None)
    p_zf_viz.add_argument("--limit", type=int, default=20)
    p_zf_viz.set_defaults(func=cmd_visualize_ellipsoid_zfix_3d)

    p_zf_viz_nucell = sub.add_parser(
        "visualize-ellipsoid-zfix-3d-nucell",
        help="Render 20 smoke patches with both reconstructed cell and analytic nucleus surfaces",
    )
    p_zf_viz_nucell.add_argument("--config", required=True)
    p_zf_viz_nucell.add_argument("--run-id", default=None)
    p_zf_viz_nucell.add_argument("--limit", type=int, default=20)
    p_zf_viz_nucell.set_defaults(func=cmd_visualize_ellipsoid_zfix_3d_nucell)

    p_zfs_build = sub.add_parser(
        "build-ellipsoid-zfix-split-data",
        help="Build Ellipsoid_ZFix_Split data with split (8:1:1) and reuse/copy policy",
    )
    p_zfs_build.add_argument("--config", required=True)
    p_zfs_build.add_argument("--run-id", default=None)
    p_zfs_build.set_defaults(func=cmd_build_ellipsoid_zfix_split_data)

    p_zfs_train = sub.add_parser(
        "train-ellipsoid-zfix-split",
        help="Train Ellipsoid_ZFix_Split with train/val/test + early stopping + ReduceLROnPlateau",
    )
    p_zfs_train.add_argument("--config", required=True)
    p_zfs_train.add_argument("--run-id", default=None)
    p_zfs_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_zfs_train.set_defaults(func=cmd_train_ellipsoid_zfix_split)

    p_zfs_pred = sub.add_parser(
        "predict-ellipsoid-zfix-split",
        help="Predict Ellipsoid_ZFix_Split parameters with a trained checkpoint",
    )
    p_zfs_pred.add_argument("--config", required=True)
    p_zfs_pred.add_argument("--run-id", default=None)
    p_zfs_pred.add_argument("--ckpt", default=None)
    p_zfs_pred.set_defaults(func=cmd_predict_ellipsoid_zfix_split)

    p_zfs_viz = sub.add_parser(
        "visualize-ellipsoid-zfix-split-3d",
        help="Render 20 smoke patches for Ellipsoid_ZFix_Split",
    )
    p_zfs_viz.add_argument("--config", required=True)
    p_zfs_viz.add_argument("--run-id", default=None)
    p_zfs_viz.add_argument("--limit", type=int, default=20)
    p_zfs_viz.set_defaults(func=cmd_visualize_ellipsoid_zfix_split_3d)

    p_zfs_viz_nucell = sub.add_parser(
        "visualize-ellipsoid-zfix-split-3d-nucell",
        help="Render 20 smoke patches with both reconstructed cell and analytic nucleus surfaces for Ellipsoid_ZFix_Split",
    )
    p_zfs_viz_nucell.add_argument("--config", required=True)
    p_zfs_viz_nucell.add_argument("--run-id", default=None)
    p_zfs_viz_nucell.add_argument("--limit", type=int, default=20)
    p_zfs_viz_nucell.set_defaults(func=cmd_visualize_ellipsoid_zfix_split_3d_nucell)

    p_z0_build = sub.add_parser(
        "build-ellipsoid-z0-multihead-nuczsoft-data",
        help="Build Ellipsoid_Z0_MultiHead_NucZSoft data with split (8:1:1) and reuse/copy policy",
    )
    p_z0_build.add_argument("--config", required=True)
    p_z0_build.add_argument("--run-id", default=None)
    p_z0_build.set_defaults(func=cmd_build_ellipsoid_z0_multihead_nuczsoft_data)

    p_z0_train = sub.add_parser(
        "train-ellipsoid-z0-multihead-nuczsoft",
        help="Train Ellipsoid_Z0_MultiHead_NucZSoft with z_cell/z_nuc multi-head and z-range soft constraint",
    )
    p_z0_train.add_argument("--config", required=True)
    p_z0_train.add_argument("--run-id", default=None)
    p_z0_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_z0_train.set_defaults(func=cmd_train_ellipsoid_z0_multihead_nuczsoft)

    p_z0_pred = sub.add_parser(
        "predict-ellipsoid-z0-multihead-nuczsoft",
        help="Predict Ellipsoid_Z0_MultiHead_NucZSoft parameters with a trained checkpoint",
    )
    p_z0_pred.add_argument("--config", required=True)
    p_z0_pred.add_argument("--run-id", default=None)
    p_z0_pred.add_argument("--ckpt", default=None)
    p_z0_pred.set_defaults(func=cmd_predict_ellipsoid_z0_multihead_nuczsoft)

    p_z0_viz = sub.add_parser(
        "visualize-ellipsoid-z0-multihead-nuczsoft-3d",
        help="Render 20 smoke patches for Ellipsoid_Z0_MultiHead_NucZSoft",
    )
    p_z0_viz.add_argument("--config", required=True)
    p_z0_viz.add_argument("--run-id", default=None)
    p_z0_viz.add_argument("--limit", type=int, default=20)
    p_z0_viz.set_defaults(func=cmd_visualize_ellipsoid_z0_multihead_nuczsoft_3d)

    p_z0_viz_nucell = sub.add_parser(
        "visualize-ellipsoid-z0-multihead-nuczsoft-3d-nucell",
        help="Render 20 smoke patches with both reconstructed cell and analytic nucleus surfaces for Ellipsoid_Z0_MultiHead_NucZSoft",
    )
    p_z0_viz_nucell.add_argument("--config", required=True)
    p_z0_viz_nucell.add_argument("--run-id", default=None)
    p_z0_viz_nucell.add_argument("--limit", type=int, default=20)
    p_z0_viz_nucell.set_defaults(func=cmd_visualize_ellipsoid_z0_multihead_nuczsoft_3d_nucell)

    p_z0s_build = sub.add_parser(
        "build-ellipsoid-z0-nuczspread-data",
        help="Build Ellipsoid_Z0_NucZSpread data with split (8:1:1) and reuse/copy policy",
    )
    p_z0s_build.add_argument("--config", required=True)
    p_z0s_build.add_argument("--run-id", default=None)
    p_z0s_build.set_defaults(func=cmd_build_ellipsoid_z0_nuczspread_data)

    p_z0s_train = sub.add_parser(
        "train-ellipsoid-z0-nuczspread",
        help="Train Ellipsoid_Z0_NucZSpread with zrange + zspread prior",
    )
    p_z0s_train.add_argument("--config", required=True)
    p_z0s_train.add_argument("--run-id", default=None)
    p_z0s_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_z0s_train.set_defaults(func=cmd_train_ellipsoid_z0_nuczspread)

    p_z0s_pred = sub.add_parser(
        "predict-ellipsoid-z0-nuczspread",
        help="Predict Ellipsoid_Z0_NucZSpread parameters with a trained checkpoint",
    )
    p_z0s_pred.add_argument("--config", required=True)
    p_z0s_pred.add_argument("--run-id", default=None)
    p_z0s_pred.add_argument("--ckpt", default=None)
    p_z0s_pred.set_defaults(func=cmd_predict_ellipsoid_z0_nuczspread)

    p_z0s_viz = sub.add_parser(
        "visualize-ellipsoid-z0-nuczspread-3d",
        help="Render 20 smoke patches for Ellipsoid_Z0_NucZSpread",
    )
    p_z0s_viz.add_argument("--config", required=True)
    p_z0s_viz.add_argument("--run-id", default=None)
    p_z0s_viz.add_argument("--limit", type=int, default=20)
    p_z0s_viz.set_defaults(func=cmd_visualize_ellipsoid_z0_nuczspread_3d)

    p_z0s_viz_nucell = sub.add_parser(
        "visualize-ellipsoid-z0-nuczspread-3d-nucell",
        help="Render 20 smoke patches with both reconstructed cell and analytic nucleus surfaces for Ellipsoid_Z0_NucZSpread",
    )
    p_z0s_viz_nucell.add_argument("--config", required=True)
    p_z0s_viz_nucell.add_argument("--run-id", default=None)
    p_z0s_viz_nucell.add_argument("--limit", type=int, default=20)
    p_z0s_viz_nucell.set_defaults(func=cmd_visualize_ellipsoid_z0_nuczspread_3d_nucell)

    p_lp_build = sub.add_parser(
        "build-ellipsoid-local-packing-data",
        help="Build Ellipsoid_Local_Packing data with split (8:1:1) and reuse/copy policy",
    )
    p_lp_build.add_argument("--config", required=True)
    p_lp_build.add_argument("--run-id", default=None)
    p_lp_build.set_defaults(func=cmd_build_ellipsoid_local_packing_data)

    p_lp_train = sub.add_parser(
        "train-ellipsoid-local-packing",
        help="Train Ellipsoid_Local_Packing with local packing losses (sep + contact)",
    )
    p_lp_train.add_argument("--config", required=True)
    p_lp_train.add_argument("--run-id", default=None)
    p_lp_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_lp_train.set_defaults(func=cmd_train_ellipsoid_local_packing)

    p_lp_pred = sub.add_parser(
        "predict-ellipsoid-local-packing",
        help="Predict Ellipsoid_Local_Packing parameters with a trained checkpoint",
    )
    p_lp_pred.add_argument("--config", required=True)
    p_lp_pred.add_argument("--run-id", default=None)
    p_lp_pred.add_argument("--ckpt", default=None)
    p_lp_pred.set_defaults(func=cmd_predict_ellipsoid_local_packing)

    p_lp_viz = sub.add_parser(
        "visualize-ellipsoid-local-packing-3d",
        help="Render 20 smoke/full patches for Ellipsoid_Local_Packing",
    )
    p_lp_viz.add_argument("--config", required=True)
    p_lp_viz.add_argument("--run-id", default=None)
    p_lp_viz.add_argument("--limit", type=int, default=20)
    p_lp_viz.set_defaults(func=cmd_visualize_ellipsoid_local_packing_3d)

    p_lp_viz_nucell = sub.add_parser(
        "visualize-ellipsoid-local-packing-3d-nucell",
        help="Render 20 patches with both reconstructed cell and analytic nucleus surfaces for Ellipsoid_Local_Packing",
    )
    p_lp_viz_nucell.add_argument("--config", required=True)
    p_lp_viz_nucell.add_argument("--run-id", default=None)
    p_lp_viz_nucell.add_argument("--limit", type=int, default=20)
    p_lp_viz_nucell.set_defaults(func=cmd_visualize_ellipsoid_local_packing_3d_nucell)

    p_lpa_build = sub.add_parser(
        "build-ellipsoid-local-packing-axis-data",
        help="Build Ellipsoid_Local_Packing_Axis data with split (8:1:1) and reuse/copy policy",
    )
    p_lpa_build.add_argument("--config", required=True)
    p_lpa_build.add_argument("--run-id", default=None)
    p_lpa_build.set_defaults(func=cmd_build_ellipsoid_local_packing_axis_data)

    p_lpa_train = sub.add_parser(
        "train-ellipsoid-local-packing-axis",
        help="Train Ellipsoid_Local_Packing_Axis with anisotropic axis-support prior",
    )
    p_lpa_train.add_argument("--config", required=True)
    p_lpa_train.add_argument("--run-id", default=None)
    p_lpa_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_lpa_train.set_defaults(func=cmd_train_ellipsoid_local_packing_axis)

    p_lpa_pred = sub.add_parser(
        "predict-ellipsoid-local-packing-axis",
        help="Predict Ellipsoid_Local_Packing_Axis parameters with a trained checkpoint",
    )
    p_lpa_pred.add_argument("--config", required=True)
    p_lpa_pred.add_argument("--run-id", default=None)
    p_lpa_pred.add_argument("--ckpt", default=None)
    p_lpa_pred.set_defaults(func=cmd_predict_ellipsoid_local_packing_axis)

    p_lpa_viz = sub.add_parser(
        "visualize-ellipsoid-local-packing-axis-3d",
        help="Render 20 smoke/full patches for Ellipsoid_Local_Packing_Axis",
    )
    p_lpa_viz.add_argument("--config", required=True)
    p_lpa_viz.add_argument("--run-id", default=None)
    p_lpa_viz.add_argument("--limit", type=int, default=20)
    p_lpa_viz.set_defaults(func=cmd_visualize_ellipsoid_local_packing_axis_3d)

    p_lpa_viz_nucell = sub.add_parser(
        "visualize-ellipsoid-local-packing-axis-3d-nucell",
        help="Render 20 patches with both reconstructed cell and analytic nucleus surfaces for Ellipsoid_Local_Packing_Axis",
    )
    p_lpa_viz_nucell.add_argument("--config", required=True)
    p_lpa_viz_nucell.add_argument("--run-id", default=None)
    p_lpa_viz_nucell.add_argument("--limit", type=int, default=20)
    p_lpa_viz_nucell.set_defaults(func=cmd_visualize_ellipsoid_local_packing_axis_3d_nucell)

    p_lpd_build = sub.add_parser(
        "build-ellipsoid-local-packing-densityz-data",
        help="Build Ellipsoid_Local_Packing_DensityZ data with split (8:1:1) and reuse/copy policy",
    )
    p_lpd_build.add_argument("--config", required=True)
    p_lpd_build.add_argument("--run-id", default=None)
    p_lpd_build.set_defaults(func=cmd_build_ellipsoid_local_packing_densityz_data)

    p_lpd_train = sub.add_parser(
        "train-ellipsoid-local-packing-densityz",
        help="Train Ellipsoid_Local_Packing_DensityZ with local packing + 2D density thickness prior",
    )
    p_lpd_train.add_argument("--config", required=True)
    p_lpd_train.add_argument("--run-id", default=None)
    p_lpd_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_lpd_train.set_defaults(func=cmd_train_ellipsoid_local_packing_densityz)

    p_lpd_pred = sub.add_parser(
        "predict-ellipsoid-local-packing-densityz",
        help="Predict Ellipsoid_Local_Packing_DensityZ parameters with a trained checkpoint",
    )
    p_lpd_pred.add_argument("--config", required=True)
    p_lpd_pred.add_argument("--run-id", default=None)
    p_lpd_pred.add_argument("--ckpt", default=None)
    p_lpd_pred.set_defaults(func=cmd_predict_ellipsoid_local_packing_densityz)

    p_lpd_viz = sub.add_parser(
        "visualize-ellipsoid-local-packing-densityz-3d",
        help="Render 20 smoke/full patches for Ellipsoid_Local_Packing_DensityZ",
    )
    p_lpd_viz.add_argument("--config", required=True)
    p_lpd_viz.add_argument("--run-id", default=None)
    p_lpd_viz.add_argument("--limit", type=int, default=20)
    p_lpd_viz.set_defaults(func=cmd_visualize_ellipsoid_local_packing_densityz_3d)

    p_lpd_viz_nucell = sub.add_parser(
        "visualize-ellipsoid-local-packing-densityz-3d-nucell",
        help="Render 20 patches with both reconstructed cell and analytic nucleus surfaces for Ellipsoid_Local_Packing_DensityZ",
    )
    p_lpd_viz_nucell.add_argument("--config", required=True)
    p_lpd_viz_nucell.add_argument("--run-id", default=None)
    p_lpd_viz_nucell.add_argument("--limit", type=int, default=20)
    p_lpd_viz_nucell.set_defaults(func=cmd_visualize_ellipsoid_local_packing_densityz_3d_nucell)

    p_elc_build = sub.add_parser(
        "build-ellipsoid-layer-continuation-data",
        help="Build Ellipsoid_Layer_Continuation data (symlink/copy from DensityZ or masks)",
    )
    p_elc_build.add_argument("--config", required=True)
    p_elc_build.add_argument("--run-id", default=None)
    p_elc_build.set_defaults(func=cmd_build_ellipsoid_layer_continuation_data)

    p_elc_train = sub.add_parser(
        "train-ellipsoid-layer-continuation",
        help="Train Ellipsoid_Layer_Continuation (layer continuation + packing, no densityz/contact)",
    )
    p_elc_train.add_argument("--config", required=True)
    p_elc_train.add_argument("--run-id", default=None)
    p_elc_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_elc_train.set_defaults(func=cmd_train_ellipsoid_layer_continuation)

    p_elc_pred = sub.add_parser(
        "predict-ellipsoid-layer-continuation",
        help="Predict Ellipsoid_Layer_Continuation parameters with a trained checkpoint",
    )
    p_elc_pred.add_argument("--config", required=True)
    p_elc_pred.add_argument("--run-id", default=None)
    p_elc_pred.add_argument("--ckpt", default=None)
    p_elc_pred.set_defaults(func=cmd_predict_ellipsoid_layer_continuation)

    p_elc_viz = sub.add_parser(
        "visualize-ellipsoid-layer-continuation-3d",
        help="Render smoke patches for Ellipsoid_Layer_Continuation",
    )
    p_elc_viz.add_argument("--config", required=True)
    p_elc_viz.add_argument("--run-id", default=None)
    p_elc_viz.add_argument("--limit", type=int, default=20)
    p_elc_viz.set_defaults(func=cmd_visualize_ellipsoid_layer_continuation_3d)

    p_elc_viz_nucell = sub.add_parser(
        "visualize-ellipsoid-layer-continuation-3d-nucell",
        help="Render smoke patches with cell + Fibonacci nucleus for Ellipsoid_Layer_Continuation",
    )
    p_elc_viz_nucell.add_argument("--config", required=True)
    p_elc_viz_nucell.add_argument("--run-id", default=None)
    p_elc_viz_nucell.add_argument("--limit", type=int, default=20)
    p_elc_viz_nucell.set_defaults(func=cmd_visualize_ellipsoid_layer_continuation_3d_nucell)

    p_elc_opt = sub.add_parser(
        "optuna-ellipsoid-layer-continuation",
        help="Optuna search over ELC loss lambdas; default objective S_val=L_contain3d+500*L_iso+10*L_sep (configurable)",
    )
    p_elc_opt.add_argument("--config", required=True)
    p_elc_opt.add_argument("--run-id", default=None)
    p_elc_opt.set_defaults(func=cmd_optuna_ellipsoid_layer_continuation)

    p_elc_opt_target = sub.add_parser(
        "optuna-ellipsoid-layer-continuation-target",
        help="Run target-driven S_val Optuna for ELC (relative-over-target penalties + Huber-like smoothing)",
    )
    p_elc_opt_target.add_argument("--config", required=True)
    p_elc_opt_target.add_argument("--run-id", default=None)
    p_elc_opt_target.set_defaults(func=cmd_optuna_ellipsoid_layer_continuation_target)

    p_elc_top_nucell = sub.add_parser(
        "render-optuna-top-models-nucell-gallery",
        help="For each rank_*.pt in Top_Models: predict smoke patches only, NucleusCell viz (limit each), one combined HTML",
    )
    p_elc_top_nucell.add_argument("--config", required=True)
    p_elc_top_nucell.add_argument("--run-id", required=True)
    p_elc_top_nucell.add_argument(
        "--top-models-dir",
        default=None,
        help="Directory containing rank_*.pt; default Ellipsoid_Layer_Continuation_Optuna/<experiment>/Top_Models under --run-id",
    )
    p_elc_top_nucell.add_argument(
        "--optuna-experiment-name",
        default="sval_contain_iso_sep",
        help="Experiment folder name under Ellipsoid_Layer_Continuation_Optuna (used only if --top-models-dir omitted)",
    )
    p_elc_top_nucell.add_argument(
        "--render-bundle-name",
        default="nucell_top_models_bundle",
        help="Subfolder under the Optuna experiment dir (next to Top_Models) for all renders + gallery HTML",
    )
    p_elc_top_nucell.add_argument("--limit", type=int, default=5)
    p_elc_top_nucell.set_defaults(func=cmd_render_optuna_top_models_nucell_gallery)

    p_irg_build = sub.add_parser(
        "build-elc-iso-radius-grow-data",
        help="Build Ellipsoid_Layer_Continuation_IsoRadiusGrow/Data (prefers symlink reuse of existing ELC/Data)",
    )
    p_irg_build.add_argument("--config", required=True)
    p_irg_build.add_argument("--run-id", default=None)
    p_irg_build.set_defaults(func=cmd_build_elc_iso_radius_grow_data)

    p_irg_train = sub.add_parser(
        "train-elc-iso-radius-grow",
        help="Train ELC-IsoRadiusGrow (single-parameter r_grow plateau + Frobenius iso)",
    )
    p_irg_train.add_argument("--config", required=True)
    p_irg_train.add_argument("--run-id", default=None)
    p_irg_train.add_argument("--stage", choices=["smoke", "full"], required=True)
    p_irg_train.add_argument(
        "--warm-start-ckpt",
        default=None,
        help="Optional .pt with model_state (e.g. phase1 elc_iso_radius_grow_best.pt); overrides ELC_IRG_WARM_START_CKPT",
    )
    p_irg_train.set_defaults(func=cmd_train_elc_iso_radius_grow)

    p_irg_pred = sub.add_parser(
        "predict-elc-iso-radius-grow",
        help="Predict ELC-IsoRadiusGrow parameters with a trained checkpoint",
    )
    p_irg_pred.add_argument("--config", required=True)
    p_irg_pred.add_argument("--run-id", default=None)
    p_irg_pred.add_argument("--ckpt", default=None)
    p_irg_pred.set_defaults(func=cmd_predict_elc_iso_radius_grow)

    p_irg_viz = sub.add_parser(
        "visualize-elc-iso-radius-grow-3d",
        help="Render smoke patches for ELC-IsoRadiusGrow",
    )
    p_irg_viz.add_argument("--config", required=True)
    p_irg_viz.add_argument("--run-id", default=None)
    p_irg_viz.add_argument("--limit", type=int, default=20)
    p_irg_viz.set_defaults(func=cmd_visualize_elc_iso_radius_grow_3d)

    p_irg_viz_nucell = sub.add_parser(
        "visualize-elc-iso-radius-grow-3d-nucell",
        help="Render smoke patches (cell + Fibonacci nucleus) for ELC-IsoRadiusGrow",
    )
    p_irg_viz_nucell.add_argument("--config", required=True)
    p_irg_viz_nucell.add_argument("--run-id", default=None)
    p_irg_viz_nucell.add_argument("--limit", type=int, default=20)
    p_irg_viz_nucell.set_defaults(func=cmd_visualize_elc_iso_radius_grow_3d_nucell)

    p_irg_lmdb = sub.add_parser(
        "build-elc-iso-radius-grow-lmdb",
        help=(
            "Pack a fixed training subset (and optionally full val) of "
            "Ellipsoid_Layer_Continuation_IsoRadiusGrow into a single LMDB bundle, "
            "consumable by the optuna-target pipeline via lmdb_store.use=true."
        ),
    )
    p_irg_lmdb.add_argument("--config", required=True)
    p_irg_lmdb.add_argument("--run-id", default=None)
    p_irg_lmdb.add_argument(
        "--bundle-name",
        default=None,
        help=(
            "Subfolder under Ellipsoid_Layer_Continuation_IsoRadiusGrow/Lmdb/ "
            "(default: 'optuna_fixed_subset')"
        ),
    )
    p_irg_lmdb.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help=(
            "Training subset size to freeze into LMDB "
            "(default: elc_iso_radius_grow_optuna_target.fixed_train_subset_size, else 4000)"
        ),
    )
    p_irg_lmdb.add_argument(
        "--subset-seed",
        type=int,
        default=None,
        help=(
            "Seed for deterministic subset selection (default: "
            "elc_iso_radius_grow_optuna_target.fixed_train_subset_seed, else seed, else 42)"
        ),
    )
    p_irg_lmdb.add_argument(
        "--include-val",
        dest="include_val",
        action="store_true",
        default=True,
        help="Also pack the full validation split (default: on)",
    )
    p_irg_lmdb.add_argument(
        "--no-include-val",
        dest="include_val",
        action="store_false",
        help="Skip the validation split; only pack the training subset",
    )
    p_irg_lmdb.set_defaults(func=cmd_build_elc_iso_radius_grow_lmdb)

    p_irg_opt_target = sub.add_parser(
        "optuna-elc-iso-radius-grow-target",
        help="Target-driven S_val Optuna for ELC-IsoRadiusGrow (r_grow is a FIXED prior, not a search dim)",
    )
    p_irg_opt_target.add_argument("--config", required=True)
    p_irg_opt_target.add_argument("--run-id", default=None)
    p_irg_opt_target.set_defaults(func=cmd_optuna_elc_iso_radius_grow_target)

    p_irg_top_nucell = sub.add_parser(
        "render-optuna-elc-iso-radius-grow-top-models-nucell-gallery",
        help="NucleusCell gallery for each rank_*.pt under Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target/<exp>/Top_Models",
    )
    p_irg_top_nucell.add_argument("--config", required=True)
    p_irg_top_nucell.add_argument("--run-id", required=True)
    p_irg_top_nucell.add_argument(
        "--top-models-dir",
        default=None,
        help="Directory containing rank_*.pt; default .../Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target/<experiment>/Top_Models",
    )
    p_irg_top_nucell.add_argument(
        "--optuna-experiment-name",
        default="sval_target_huber",
        help="Experiment folder under Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target (used when --top-models-dir omitted)",
    )
    p_irg_top_nucell.add_argument(
        "--render-bundle-name",
        default="nucell_top_models_bundle",
        help="Subfolder (next to Top_Models) that collects all per-model renders + gallery HTML",
    )
    p_irg_top_nucell.add_argument("--limit", type=int, default=5)
    p_irg_top_nucell.set_defaults(func=cmd_render_optuna_elc_iso_radius_grow_top_models_nucell_gallery)

    p_irg_opt_trial_nucell = sub.add_parser(
        "visualize-optuna-elc-iso-trial-nucell",
        help="NucleusCell viz for one Optuna trial_*.pt; writes under "
        "Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target/<experiment>/Visualizations_NucleusCell/<subdir>/",
    )
    p_irg_opt_trial_nucell.add_argument("--config", required=True)
    p_irg_opt_trial_nucell.add_argument("--run-id", default=None)
    p_irg_opt_trial_nucell.add_argument(
        "--ckpt",
        required=True,
        help="Path to trial_*.pt (e.g. .../Trial_Models/trial_0002_best.pt)",
    )
    p_irg_opt_trial_nucell.add_argument(
        "--optuna-experiment-name",
        default="sval_target_huber",
        help="Folder under Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target",
    )
    p_irg_opt_trial_nucell.add_argument(
        "--viz-subdir",
        default=None,
        help="Name under Visualizations_NucleusCell/ (default: sanitized checkpoint stem)",
    )
    p_irg_opt_trial_nucell.add_argument("--limit", type=int, default=20)
    p_irg_opt_trial_nucell.set_defaults(func=cmd_visualize_optuna_elc_iso_trial_nucell)

    p_lpd_opt = sub.add_parser(
        "optuna-ellipsoid-local-packing-densityz",
        help="Run Optuna search for J = L_contain3d + alpha*L_sep + beta*L_axis on Ellipsoid_Local_Packing_DensityZ",
    )
    p_lpd_opt.add_argument("--config", required=True)
    p_lpd_opt.add_argument("--run-id", default=None)
    p_lpd_opt.set_defaults(func=cmd_optuna_ellipsoid_local_packing_densityz)

    p_lpd_opt_viz = sub.add_parser(
        "visualize-optuna-ellipsoid-local-packing-densityz",
        help="Render Optuna study/diagnostic visualizations for one or all experiments in the run",
    )
    p_lpd_opt_viz.add_argument("--config", required=True)
    p_lpd_opt_viz.add_argument("--run-id", default=None)
    p_lpd_opt_viz.add_argument("--experiment-name", default=None)
    p_lpd_opt_viz.set_defaults(func=cmd_visualize_optuna_ellipsoid_local_packing_densityz)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
