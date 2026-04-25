"""Redraw dim-control comparison figures from an existing out_root (no re-train).

On HPC, prefer the wrapper script (short ssh command; see hpc_ssh_run.md):
  Code/BRACS/downstream_roi_cls_v1/scripts/plot_dimctrl_hpc.sh
Environment and path mapping: Knowledge/Basic/hpc_environment_prompt.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .dimctrl_plots import write_dimctrl_figures
from .io_utils import map_project_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot f2d vs f2d_dummy vs all (+ optional bootstrap Δ grid).")
    ap.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="Run directory containing metrics/ and figs/ (e.g. Result/BRACS/downstream_roi_cls_v1_dimctrl)",
    )
    args = ap.parse_args()
    root = map_project_path(args.out_root.expanduser().resolve())
    metrics = root / "metrics"
    figs = root / "figs"
    paths = write_dimctrl_figures(metrics, figs, dim_enabled=True)
    if not paths:
        raise SystemExit("No figures written (need ablation_table.csv with f2d_dummy column).")
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
