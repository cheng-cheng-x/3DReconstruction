"""Plot N:C distribution box plots for BRACS classes/groups."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io_utils import Dirs, load_config, map_project_path, setup_logging
from .merge import CLASS7_ORDER, GROUP3_ORDER


LOGGER_NAME = "bracs.analysis_ncr"


def _boxplot_ax(ax, data: List[np.ndarray], labels: List[str], *, title: str):
    ax.boxplot(
        data,
        labels=labels,
        showfliers=False,
        whis=(5, 95),
        patch_artist=True,
        boxprops={"facecolor": "#DCE9F9", "edgecolor": "#2F4B7C", "linewidth": 1.0},
        medianprops={"color": "#B00020", "linewidth": 1.2},
        whiskerprops={"color": "#2F4B7C", "linewidth": 1.0},
        capprops={"color": "#2F4B7C", "linewidth": 1.0},
    )
    ax.set_title(title)
    ax.set_ylabel("N:C ratio (V_nuc / (V_cell - V_nuc))")
    ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.25)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def plot_all(df: pd.DataFrame, *, out_dir: Path, kind: str):
    if kind == "class7":
        order = CLASS7_ORDER
        col = "label_7"
        title = "BRACS N:C ratio by 7-class (all splits)"
        out_name = "box_7class_all.png"
    else:
        order = GROUP3_ORDER
        col = "label_3"
        title = "BRACS N:C ratio by 3-group (all splits)"
        out_name = "box_3group_all.png"

    data = [df.loc[df[col] == lab, "nc_ratio"].dropna().to_numpy() for lab in order]
    fig, ax = plt.subplots(figsize=(11, 4))
    _boxplot_ax(ax, data, order, title=title)
    _save(fig, out_dir / out_name)
    plt.close(fig)


def plot_by_split(df: pd.DataFrame, *, out_dir: Path, kind: str):
    if kind == "class7":
        order = CLASS7_ORDER
        col = "label_7"
        out_name = "box_7class_by_split.png"
    else:
        order = GROUP3_ORDER
        col = "label_3"
        out_name = "box_3group_by_split.png"

    requested = ["train", "val", "test"]
    present = [s for s in requested if (df["split"] == s).any()]
    if not present:
        return

    fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4), sharey=True)
    if len(present) == 1:
        axes = [axes]
    for ax, split in zip(axes, present):
        sdf = df[df["split"] == split]
        data = [sdf.loc[sdf[col] == lab, "nc_ratio"].dropna().to_numpy() for lab in order]
        _boxplot_ax(ax, data, order, title=f"{kind} (split={split})")
        ax.set_xlabel("")
    _save(fig, out_dir / out_name)
    plt.close(fig)


def plot_violin_7class(df: pd.DataFrame, *, out_dir: Path):
    order = CLASS7_ORDER
    fig, ax = plt.subplots(figsize=(11, 4))
    raw = [(lab, df.loc[df["label_7"] == lab, "nc_ratio"].dropna().to_numpy()) for lab in order]
    # matplotlib.violinplot cannot accept empty arrays.
    pairs = [(lab, arr) for (lab, arr) in raw if arr.size > 0]
    if not pairs:
        _save(fig, out_dir / "violin_7class_all.png")
        plt.close(fig)
        return
    labels = [lab for (lab, _arr) in pairs]
    data = [_arr for (_lab, _arr) in pairs]
    parts = ax.violinplot(data, showmeans=False, showmedians=True, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor("#DCE9F9")
        pc.set_edgecolor("#2F4B7C")
        pc.set_alpha(0.9)
    ax.set_xticks(np.arange(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_title("BRACS N:C ratio by 7-class (violin, all splits)")
    ax.set_ylabel("N:C ratio (log scale)")
    ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.25)
    _save(fig, out_dir / "violin_7class_all.png")
    plt.close(fig)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Plot BRACS N:C ratio distributions")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    raw = load_config(cfg_path)
    out_root = map_project_path(Path(raw["out_root"]).expanduser()).resolve()
    dirs = Dirs.make(out_root)
    logger = setup_logging(dirs.logs, name=LOGGER_NAME)

    all_p = dirs.tables / "ncr_all.parquet"
    if not all_p.is_file():
        raise FileNotFoundError(f"missing merged table: {all_p}")
    df = pd.read_parquet(all_p)
    # Keep only positive values for log-scale plots.
    df = df[df["nc_ratio"] > 0].reset_index(drop=True)

    logger.info("plot start rows=%d out_root=%s", len(df), out_root)
    plot_all(df, out_dir=dirs.figs, kind="class7")
    plot_by_split(df, out_dir=dirs.figs, kind="class7")
    plot_all(df, out_dir=dirs.figs, kind="group3")
    plot_by_split(df, out_dir=dirs.figs, kind="group3")
    plot_violin_7class(df, out_dir=dirs.figs)
    logger.info("plot done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

