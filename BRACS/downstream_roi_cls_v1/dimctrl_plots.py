"""Figures comparing f2d vs f2d_dummy vs all (dimension-control narrative)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

# Table 10 palette–friendly, print-safe
COL_F2D = "#4C78A8"
COL_DUMMY = "#B279A2"  # muted purple = "random / null" channel
COL_ALL = "#54A24B"

_MODEL_ORDER = ["lr", "linsvm", "rbfsvm", "knn", "rf", "hgbdt", "mlp"]
_TRIPLET = ("f2d", "f2d_dummy", "all")


def _mean_from_ablation_cell(val: object) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    s = str(val).strip()
    if not s:
        return float("nan")
    m = re.match(r"^([0-9.+-eE]+)", s)
    if not m:
        return float("nan")
    return float(m.group(1))


def _models_with_triplet(df: pd.DataFrame, task: str) -> List[str]:
    sub = df[df["task"].astype(str) == task]
    out: List[str] = []
    for m in _MODEL_ORDER:
        row = sub[sub["model"].astype(str) == m]
        if len(row) != 1:
            continue
        r = row.iloc[0]
        vals = [_mean_from_ablation_cell(r.get(c)) for c in _TRIPLET]
        if all(np.isfinite(v) for v in vals):
            out.append(m)
    return out


def plot_macro_f1_grouped_T3T7(ablation_csv: Path, out_png: Path) -> bool:
    """Grouped bars: one panel T3, one T7; models on x, three bars each."""
    df = pd.read_csv(ablation_csv)
    needed = {"task", "model", "f2d", "f2d_dummy", "all"}
    if not needed.issubset(df.columns):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=False)
    width = 0.24

    for ax, task in zip(axes, ("T3", "T7")):
        models = _models_with_triplet(df, task)
        if not models:
            ax.set_visible(False)
            continue
        n = len(models)
        xs = np.arange(n)
        ys = np.zeros((n, 3), dtype=np.float64)
        for i, m in enumerate(models):
            row = df[(df["task"] == task) & (df["model"] == m)].iloc[0]
            for j, c in enumerate(_TRIPLET):
                ys[i, j] = _mean_from_ablation_cell(row.get(c))

        ax.bar(xs - width, ys[:, 0], width, label="f2d (2D-only)", color=COL_F2D, edgecolor="white", linewidth=0.5)
        ax.bar(xs, ys[:, 1], width, label="f2d_dummy (+random, dim=F3D)", color=COL_DUMMY, edgecolor="white", linewidth=0.5)
        ax.bar(xs + width, ys[:, 2], width, label="all (2D+true 3D)", color=COL_ALL, edgecolor="white", linewidth=0.5)

        lo = float(np.nanmin(ys)) - 0.03
        hi = float(np.nanmax(ys)) + 0.03
        ax.set_ylim(max(0.0, lo), min(1.0, hi))
        ax.set_xticks(xs)
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_ylabel("Macro-F1 (test)")
        ax.set_title(f"{task}: f2d vs f2d_dummy vs all")
        ax.axhline(0.0, color="#333", linewidth=0.4, alpha=0.3)
        ax.grid(axis="y", alpha=0.25)

    handles, labels = [], []
    for ax in axes:
        h, lab = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, lab
            break
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def _read_sig_delta(metrics_dir: Path, task: str, slug: str) -> Optional[pd.DataFrame]:
    p = metrics_dir / f"significance_{task}_{slug}.csv"
    if not p.is_file():
        return None
    return pd.read_csv(p)


def plot_bootstrap_delta_grid(metrics_dir: Path, out_png: Path) -> bool:
    """2×2 grid: T3/T7 × (all−f2d_dummy, f2d_dummy−f2d). Horizontal intervals = mean [CI]."""
    specs: List[Tuple[int, int, str, str, str]] = [
        (0, 0, "T3", "all_vs_f2d_dummy", r"$\Delta$ macro-F1: all $-$ f2d_dummy"),
        (0, 1, "T3", "f2d_dummy_vs_f2d", r"$\Delta$ macro-F1: f2d_dummy $-$ f2d"),
        (1, 0, "T7", "all_vs_f2d_dummy", r"$\Delta$ macro-F1: all $-$ f2d_dummy"),
        (1, 1, "T7", "f2d_dummy_vs_f2d", r"$\Delta$ macro-F1: f2d_dummy $-$ f2d"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0), sharex=False)
    any_ok = False
    for r, c, task, slug, title in specs:
        ax = axes[r][c]
        dfo = _read_sig_delta(metrics_dir, task, slug)
        if dfo is None or "model" not in dfo.columns:
            ax.set_axis_off()
            continue
        any_ok = True
        dfo = dfo.copy()
        dfo["model"] = dfo["model"].astype(str)
        order = [m for m in _MODEL_ORDER if m in set(dfo["model"].tolist())]
        if not order:
            ax.set_axis_off()
            continue
        dfo = dfo.set_index("model").reindex(order)
        dfo = dfo.dropna(subset=["delta_mean"], how="any")
        if len(dfo) == 0:
            ax.set_axis_off()
            continue
        y = np.arange(len(dfo))
        dm = dfo["delta_mean"].to_numpy(dtype=np.float64)
        lo = dfo["ci_low"].to_numpy(dtype=np.float64)
        hi = dfo["ci_high"].to_numpy(dtype=np.float64)
        err = np.vstack([dm - lo, hi - dm])
        ax.errorbar(dm, y, xerr=err, fmt="o", color="#333", ecolor="#666", capsize=3, markersize=4)
        ax.axvline(0.0, color="#999", linestyle="--", linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(list(dfo.index))
        ax.set_xlabel(r"$\Delta$ (paired bootstrap, seed=0)")
        ax.set_title(f"{task}: {title}")
        ax.grid(axis="x", alpha=0.25)
    if not any_ok:
        plt.close(fig)
        return False
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def write_dimctrl_figures(metrics_dir: Path, figs_dir: Path, *, dim_enabled: bool) -> List[Path]:
    """Write comparison figures if dim-control columns exist. Returns paths written."""
    written: List[Path] = []
    if not dim_enabled:
        return written
    ablation = metrics_dir / "ablation_table.csv"
    if not ablation.is_file():
        return written
    df = pd.read_csv(ablation)
    if "f2d_dummy" not in df.columns:
        return written
    p1 = figs_dir / "dimctrl_macroF1_grouped_T3T7.png"
    if plot_macro_f1_grouped_T3T7(ablation, p1):
        written.append(p1)
    p2 = figs_dir / "dimctrl_bootstrap_delta_T3T7.png"
    if plot_bootstrap_delta_grid(metrics_dir, p2):
        written.append(p2)
    return written
