from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .config import ensure_run_dirs, generate_run_id, load_yaml, set_seed, snapshot_run_meta
from .io.manifest_io import merge_patch_manifests
from .patchify.svs_sampler import patchify_svs
from .report.summary_writer import summarize_seg_runs, write_dataset_stats
from .segment.cellpose_runner import run_segment_nuclei


def setup_logger(log_path: Path) -> logging.Logger:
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

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
