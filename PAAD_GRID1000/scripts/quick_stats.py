#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path('/export/home/bs2021/haocheng/Data/3DReconstruction/Raw_Data/PAAD_GRID1000')
DATASETS = [
    'PAAD_11Z_L0_GRID1000_NOOVERLAP',
    'PAAD_DX1_L0_GRID1000_NOOVERLAP',
]


def safe_read_csv(path: Path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def main() -> None:
    print('root', ROOT)
    for name in DATASETS:
        ds = ROOT / name
        meta = ds / 'meta'
        images = ds / 'images'
        manifest_p = meta / 'patch_manifest.csv'
        summary_p = meta / 'source_summary.csv'
        failures_p = meta / 'patchify_failures.csv'

        manifest = safe_read_csv(manifest_p)
        summary = safe_read_csv(summary_p)
        failures = safe_read_csv(failures_p)

        n_manifest = int(len(manifest)) if manifest is not None else -1
        n_slides = int(manifest['source_image'].nunique()) if manifest is not None and 'source_image' in manifest.columns else -1
        n_dirs = sum(1 for p in images.iterdir() if p.is_dir()) if images.exists() else -1
        n_files = sum(1 for _ in images.rglob('*.png')) if images.exists() else -1
        n_top_files = sum(1 for p in images.iterdir() if p.is_file()) if images.exists() else -1

        n_fail_rows = int(len(failures)) if failures is not None else -1
        n_worker_fail_sum = -1
        if summary is not None and 'n_worker_failures' in summary.columns:
            n_worker_fail_sum = int(summary['n_worker_failures'].fillna(0).sum())

        print('---')
        print('dataset', name)
        print('manifest_rows', n_manifest)
        print('unique_slides', n_slides)
        print('images_png_files', n_files)
        print('images_subdirs', n_dirs)
        print('images_top_level_files', n_top_files)
        print('patchify_failures_rows', n_fail_rows)
        print('worker_failures_sum', n_worker_fail_sum)


if __name__ == '__main__':
    main()
