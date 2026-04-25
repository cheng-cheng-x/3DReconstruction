"""Figures for GMM pipeline: f2d vs f2d_dummy vs all + configured compare_pairs Δ."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

COL_F2D = "#4C78A8"
COL_DUMMY = "#B279A2"
COL_ALL = "#54A24B"

_MODEL_ORDER = ["lr", "linsvm", "rbfsvm", "knn", "rf", "hgbdt", "mlp"]
_TRIPLET = ("f2d", "f2d_dummy", "all")


def _gmm_k_and_dims(metrics_dir: Path) -> Tuple[int, int, int]:
    """Read featurize_manifest for K; return (K, dim_f2d, dim_all). dim_f2d_dummy == dim_all."""
    meta_p = metrics_dir.parent / "meta" / "featurize_manifest.json"
    k = 3
    if meta_p.is_file():
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        g = m.get("gmm") or {}
        k = int(g.get("n_components", 3))
    dim_f2d = 3 * 3 * k
    dim_all = 9 * 3 * k
    return k, dim_f2d, dim_all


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


def plot_macro_f1_grouped_T3T7(ablation_csv: Path, out_png: Path, *, metrics_dir: Optional[Path] = None) -> bool:
    """Grouped bars: T3 | T7; models on x; three bars (f2d, f2d_dummy, all)."""
    df = pd.read_csv(ablation_csv)
    needed = {"task", "model", "f2d", "f2d_dummy", "all"}
    if not needed.issubset(df.columns):
        return False

    mdir = metrics_dir if metrics_dir is not None else ablation_csv.parent
    gmm_k, dim_f2d, dim_all = _gmm_k_and_dims(mdir)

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

        ax.bar(
            xs - width,
            ys[:, 0],
            width,
            label=f"f2d ({dim_f2d}D, K={gmm_k}, 2D scalars)",
            color=COL_F2D,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.bar(
            xs,
            ys[:, 1],
            width,
            label=f"f2d_dummy ({dim_all}D, K={gmm_k}, 2D+dummies)",
            color=COL_DUMMY,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.bar(
            xs + width,
            ys[:, 2],
            width,
            label=f"all ({dim_all}D, K={gmm_k}, 2D+3D)",
            color=COL_ALL,
            edgecolor="white",
            linewidth=0.5,
        )

        lo = float(np.nanmin(ys)) - 0.03
        hi = float(np.nanmax(ys)) + 0.03
        ax.set_ylim(max(0.0, lo), min(1.0, hi))
        ax.set_xticks(xs)
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_ylabel("Macro-F1 (test)")
        ax.set_title(f"{task}: GMM encodings")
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


def plot_gmm_bootstrap_delta_grid(metrics_dir: Path, out_png: Path) -> bool:
    """T3/T7 × three compare_pairs from yaml (all−f2d, all−f2d_dummy, f2d_dummy−f2d)."""
    specs: List[Tuple[int, int, str, str, str]] = [
        (0, 0, "T3", "all_vs_f2d", r"$\Delta$ macro-F1: all $-$ f2d"),
        (0, 1, "T3", "all_vs_f2d_dummy", r"$\Delta$ macro-F1: all $-$ f2d_dummy"),
        (0, 2, "T3", "f2d_dummy_vs_f2d", r"$\Delta$ macro-F1: f2d_dummy $-$ f2d"),
        (1, 0, "T7", "all_vs_f2d", r"$\Delta$ macro-F1: all $-$ f2d"),
        (1, 1, "T7", "all_vs_f2d_dummy", r"$\Delta$ macro-F1: all $-$ f2d_dummy"),
        (1, 2, "T7", "f2d_dummy_vs_f2d", r"$\Delta$ macro-F1: f2d_dummy $-$ f2d"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.0), sharex=False)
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


def write_gmm_triplet_figures(metrics_dir: Path, figs_dir: Path) -> List[Path]:
    """Write triplet bar + Δ grid when ablation_table exists."""
    written: List[Path] = []
    ablation = metrics_dir / "ablation_table.csv"
    if not ablation.is_file():
        return written
    df = pd.read_csv(ablation)
    if not {"f2d", "f2d_dummy", "all"}.issubset(df.columns):
        return written
    p1 = figs_dir / "gmm_triplet_macroF1_grouped_T3T7.png"
    if plot_macro_f1_grouped_T3T7(ablation, p1, metrics_dir=metrics_dir):
        written.append(p1)
    p2 = figs_dir / "gmm_triplet_bootstrap_delta_T3T7.png"
    if plot_gmm_bootstrap_delta_grid(metrics_dir, p2):
        written.append(p2)
    return written


def _models_with_metric_triplet(long_df: pd.DataFrame, task: str, metric: str) -> List[str]:
    sub = long_df[(long_df["task"].astype(str) == task) & (long_df["metric"].astype(str) == metric)]
    out: List[str] = []
    for m in _MODEL_ORDER:
        row_m = sub[sub["model"].astype(str) == m]
        ok = True
        for f in _TRIPLET:
            r = row_m[row_m["feature"].astype(str) == f]
            if len(r) != 1:
                ok = False
                break
            v = float(r["mean"].iloc[0])
            if not np.isfinite(v):
                ok = False
                break
        if ok:
            out.append(m)
    return out


def _ylabel_for_metric(metric: str) -> str:
    if metric == "weighted_f1":
        return "Weighted F1 (test)"
    if metric == "balanced_accuracy":
        return "Balanced accuracy (test)"
    if metric == "accuracy":
        return "Accuracy (test)"
    if metric == "roc_auc_macro":
        return "OvR AUC macro (test)"
    if metric == "roc_auc_weighted":
        return "OvR AUC weighted (test)"
    return str(metric)


def plot_metric_grouped_T3T7_from_long(
    long_csv: Path,
    metric: str,
    out_png: Path,
    *,
    metrics_dir: Optional[Path] = None,
) -> bool:
    """Grouped bars from metrics_long.csv (same layout as macro-F1 triplet). Skips macro_f1 (use triplet figure)."""
    if metric == "macro_f1":
        return False
    df = pd.read_csv(long_csv)
    needed = {"task", "model", "feature", "metric", "mean", "std"}
    if not needed.issubset(df.columns):
        return False
    mdir = metrics_dir if metrics_dir is not None else long_csv.parent
    gmm_k, dim_f2d, dim_all = _gmm_k_and_dims(mdir)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=False)
    width = 0.24
    y_label = _ylabel_for_metric(metric)

    for ax, task in zip(axes, ("T3", "T7")):
        models = _models_with_metric_triplet(df, task, metric)
        if not models:
            ax.set_visible(False)
            continue
        n = len(models)
        xs = np.arange(n)
        ys = np.zeros((n, 3), dtype=np.float64)
        es = np.zeros((n, 3), dtype=np.float64)
        for i, m in enumerate(models):
            for j, feat in enumerate(_TRIPLET):
                row = df[(df["task"] == task) & (df["model"] == m) & (df["feature"] == feat) & (df["metric"] == metric)]
                if len(row) == 1:
                    ys[i, j] = float(row["mean"].iloc[0])
                    es[i, j] = float(row["std"].iloc[0]) if np.isfinite(row["std"].iloc[0]) else 0.0

        ax.bar(
            xs - width,
            ys[:, 0],
            width,
            yerr=es[:, 0],
            capsize=2,
            label=f"f2d ({dim_f2d}D, K={gmm_k})",
            color=COL_F2D,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.bar(
            xs,
            ys[:, 1],
            width,
            yerr=es[:, 1],
            capsize=2,
            label=f"f2d_dummy ({dim_all}D, K={gmm_k})",
            color=COL_DUMMY,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.bar(
            xs + width,
            ys[:, 2],
            width,
            yerr=es[:, 2],
            capsize=2,
            label=f"all ({dim_all}D, K={gmm_k})",
            color=COL_ALL,
            edgecolor="white",
            linewidth=0.5,
        )

        lo = float(np.nanmin(ys - es)) - 0.03
        hi = float(np.nanmax(ys + es)) + 0.03
        if metric.startswith("roc_auc") or metric in {"accuracy", "macro_f1", "weighted_f1"}:
            lo = max(0.0, lo)
            hi = min(1.0, hi + 0.02)
        else:
            lo = max(0.0, lo)
            hi = min(1.05, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(xs)
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_ylabel(y_label)
        ax.set_title(f"{task}: {metric}")
        ax.axhline(0.0, color="#333", linewidth=0.4, alpha=0.3)
        ax.grid(axis="y", alpha=0.25)

    handles, labels_leg = [], []
    for ax in axes:
        h, lab = ax.get_legend_handles_labels()
        if h:
            handles, labels_leg = h, lab
            break
    if handles:
        fig.legend(handles, labels_leg, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def write_gmm_metric_bar_figures(metrics_dir: Path, figs_dir: Path) -> List[Path]:
    """Bar charts for extra metrics from metrics_long.csv (excludes macro_f1 — triplet figure)."""
    written: List[Path] = []
    long_csv = metrics_dir / "metrics_long.csv"
    if not long_csv.is_file():
        return written
    for metric in ("weighted_f1", "balanced_accuracy", "accuracy", "roc_auc_macro", "roc_auc_weighted"):
        out = figs_dir / f"gmm_metrics_{metric}_grouped_T3T7.png"
        if plot_metric_grouped_T3T7_from_long(long_csv, metric, out, metrics_dir=metrics_dir):
            written.append(out)
    return written
