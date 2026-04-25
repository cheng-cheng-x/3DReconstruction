from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .io import load_yaml, write_json
from .stats import bootstrap_ci, lins_ccc, wilcoxon_signed_rank_zero


@dataclass
class ReportCfg:
    out_root: Path
    per_cell_parquet: Path
    per_pair_parquet: Path
    output_dir: Optional[Path] = None
    n_boot: int = 5000
    seed: int = 0


def _load_cfg(cfg_path: Path) -> ReportCfg:
    raw = load_yaml(cfg_path)
    g = raw.get("stability_report", raw) or {}
    out_root = Path(g["out_root"]).expanduser().resolve()
    output_dir = g.get("output_dir", None)
    output_dir_p = Path(str(output_dir)).expanduser().resolve() if output_dir else None
    base = output_dir_p if output_dir_p is not None else (out_root / "Evaluation")
    per_cell = Path(str(g.get("per_cell_parquet", base / "per_cell_metrics.parquet"))).expanduser().resolve()
    per_pair = Path(str(g.get("per_pair_parquet", base / "per_pair_metrics.parquet"))).expanduser().resolve()
    return ReportCfg(out_root=out_root, per_cell_parquet=per_cell, per_pair_parquet=per_pair, output_dir=output_dir_p, n_boot=int(g.get("n_boot", 5000)), seed=int(g.get("seed", 0)))


def _median_iqr(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"median": float("nan"), "q1": float("nan"), "q3": float("nan")}
    q1 = float(np.quantile(x, 0.25))
    q3 = float(np.quantile(x, 0.75))
    med = float(np.median(x))
    return {"median": med, "q1": q1, "q3": q3}


def _dispersion_median_iqr_boot(
    g: pd.DataFrame,
    col: str,
    *,
    use_abs: bool,
    out_prefix: str,
    cfg: ReportCfg,
    seed_offset: int,
) -> Dict[str, Any]:
    if col not in g.columns:
        return {}
    x = g[col].to_numpy(dtype=np.float64)
    if use_abs:
        x = np.abs(x)
    x = x[np.isfinite(x)]
    st = _median_iqr(x)
    ci = (
        bootstrap_ci(x, stat_fn=lambda z: float(np.median(z)), n_boot=cfg.n_boot, seed=cfg.seed + int(seed_offset))
        if x.size
        else (float("nan"), float("nan"))
    )
    return {
        f"{out_prefix}_median": st["median"],
        f"{out_prefix}_IQR": f"[{st['q1']:.3f}, {st['q3']:.3f}]",
        f"{out_prefix}_boot95": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
    }


def _head_metric_table_specs() -> List[Tuple[str, bool, int, str]]:
    """(per_cell col, use_abs, seed_offset, table column prefix)"""
    return [
        ("dxdy_L2", False, 10, "dxdy_L2"),
        ("d_logE_Q", False, 11, "d_logE_Q"),
        ("d_fro_Q", False, 12, "d_fro_Q"),
        ("dz_cell_raw", True, 13, "abs_dz_cell_raw"),
        ("dz_nuc_raw", True, 14, "abs_dz_nuc_raw"),
        ("dz_cell_sp", True, 15, "abs_dz_cell_sp"),
        ("dz_nuc_sp", True, 16, "abs_dz_nuc_sp"),
        ("d_ratio_z_raw", True, 17, "abs_d_ratio_z_raw"),
        ("d_ratio_z_sp", True, 18, "abs_d_ratio_z_sp"),
    ]


def _group_label(kind: str, size_a: int, size_b: int) -> str:
    if kind == "overlap":
        return "overlap-1000"
    if kind == "multiscale":
        return f"{int(size_a)}vs{int(size_b)}"
    return str(kind)


def run(cfg_path: Path) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    out_root = cfg.out_root
    eval_dir = cfg.output_dir if cfg.output_dir is not None else (out_root / "Evaluation")
    fig_dir = eval_dir / "figures"
    tab_dir = eval_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    cell = pd.read_parquet(cfg.per_cell_parquet)
    pair = pd.read_parquet(cfg.per_pair_parquet)

    # Build comparison label per row
    if "comparison" not in cell.columns:
        cell = cell.copy()
        cell["comparison"] = [
            _group_label(str(k), int(sa), int(sb))
            for k, sa, sb in zip(cell["kind"].astype(str), cell.get("size_A", 0), cell.get("size_B", 0))
        ]
    if "comparison" not in pair.columns:
        pair = pair.copy()
        pair["comparison"] = [
            _group_label(str(k), int(sa), int(sb))
            for k, sa, sb in zip(pair["kind"].astype(str), pair.get("size_A", 0), pair.get("size_B", 0))
        ]

    rows: List[Dict[str, Any]] = []
    for comp, g in cell.groupby("comparison"):
        vrel = g["V_cell_rel_diff"].to_numpy(dtype=np.float64)
        dncr = g["dNCR"].to_numpy(dtype=np.float64)
        dth = g["dtheta_deg"].to_numpy(dtype=np.float64)
        x_v = g["V_cell_A"].to_numpy(dtype=np.float64)
        y_v = g["V_cell_B"].to_numpy(dtype=np.float64)
        x_n = g["NCR_A"].to_numpy(dtype=np.float64)
        y_n = g["NCR_B"].to_numpy(dtype=np.float64)

        # Report absolute stability for V_cell_rel_diff and dNCR
        abs_vrel = np.abs(vrel[np.isfinite(vrel)])
        abs_dncr = np.abs(dncr[np.isfinite(dncr)])

        mr = pair.loc[pair["comparison"] == comp, "mr"].to_numpy(dtype=np.float64) if "mr" in pair.columns else np.array([])
        mr_stats = _median_iqr(mr)
        mr_ci = bootstrap_ci(mr, stat_fn=lambda z: float(np.median(z)), n_boot=cfg.n_boot, seed=cfg.seed) if mr.size else (float("nan"), float("nan"))

        v_stats = _median_iqr(abs_vrel)
        v_ci = bootstrap_ci(abs_vrel, stat_fn=lambda z: float(np.median(z)), n_boot=cfg.n_boot, seed=cfg.seed + 1) if abs_vrel.size else (float("nan"), float("nan"))
        n_stats = _median_iqr(abs_dncr)
        n_ci = bootstrap_ci(abs_dncr, stat_fn=lambda z: float(np.median(z)), n_boot=cfg.n_boot, seed=cfg.seed + 2) if abs_dncr.size else (float("nan"), float("nan"))
        t_stats = _median_iqr(dth)
        t_ci = bootstrap_ci(dth, stat_fn=lambda z: float(np.median(z)), n_boot=cfg.n_boot, seed=cfg.seed + 3) if dth.size else (float("nan"), float("nan"))

        row: Dict[str, Any] = {
            "comparison": comp,
            "n_pairs": int(pair.loc[pair["comparison"] == comp, :].shape[0]),
            "n_cells": int(g.shape[0]),
            "MR_median": mr_stats["median"],
            "MR_IQR": f"[{mr_stats['q1']:.3f}, {mr_stats['q3']:.3f}]",
            "MR_boot95": f"[{mr_ci[0]:.3f}, {mr_ci[1]:.3f}]",
            "abs_Vcell_rel_median": v_stats["median"],
            "abs_Vcell_rel_IQR": f"[{v_stats['q1']:.3f}, {v_stats['q3']:.3f}]",
            "abs_Vcell_rel_boot95": f"[{v_ci[0]:.3f}, {v_ci[1]:.3f}]",
            "abs_dNCR_median": n_stats["median"],
            "abs_dNCR_IQR": f"[{n_stats['q1']:.3f}, {n_stats['q3']:.3f}]",
            "abs_dNCR_boot95": f"[{n_ci[0]:.3f}, {n_ci[1]:.3f}]",
            "dtheta_deg_median": t_stats["median"],
            "dtheta_deg_IQR": f"[{t_stats['q1']:.3f}, {t_stats['q3']:.3f}]",
            "dtheta_deg_boot95": f"[{t_ci[0]:.3f}, {t_ci[1]:.3f}]",
            "CCC_Vcell": lins_ccc(x_v, y_v),
            "CCC_NCR": lins_ccc(x_n, y_n),
            "Wilcoxon_p_Vcell_rel": wilcoxon_signed_rank_zero(vrel),
            "Wilcoxon_p_dNCR": wilcoxon_signed_rank_zero(dncr),
        }
        for col, use_abs, sk, pfx in _head_metric_table_specs():
            row.update(
                _dispersion_median_iqr_boot(
                    g, col, use_abs=use_abs, out_prefix=pfx, cfg=cfg, seed_offset=sk
                )
            )
        rows.append(row)

    table = pd.DataFrame(rows).sort_values("comparison").reset_index(drop=True)
    table_csv = tab_dir / "table1.csv"
    table.to_csv(table_csv, index=False)
    table_md = tab_dir / "table1.md"
    def _to_md_fallback(df: pd.DataFrame) -> str:
        cols = [str(c) for c in df.columns.tolist()]
        lines = []
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for rec in df.to_dict(orient="records"):
            row = []
            for c in cols:
                v = rec.get(c, "")
                if isinstance(v, float):
                    if math.isnan(v):
                        row.append("")
                    else:
                        row.append(f"{v:.6g}")
                else:
                    row.append(str(v))
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines) + "\n"

    try:
        table_md.write_text(table.to_markdown(index=False) + "\n", encoding="utf-8")
    except Exception:
        table_md.write_text(_to_md_fallback(table), encoding="utf-8")

    # Figures: minimal BA plots + MR histogram
    import matplotlib.pyplot as plt

    def bland_altman(ax, x, y, title: str, xlabel: str):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        m = np.isfinite(x) & np.isfinite(y)
        x = x[m]
        y = y[m]
        if x.size == 0:
            ax.set_title(title)
            ax.text(0.5, 0.5, "no data", ha="center", va="center")
            return
        mean = (x + y) / 2.0
        diff = x - y
        md = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
        loa1 = md - 1.96 * sd
        loa2 = md + 1.96 * sd
        ax.scatter(mean, diff, s=4, alpha=0.35, linewidths=0)
        ax.axhline(md, color="black", linewidth=1)
        ax.axhline(loa1, color="black", linestyle="--", linewidth=1)
        ax.axhline(loa2, color="black", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("A - B")

    # overlap figure
    comps = sorted(table["comparison"].tolist())
    if "overlap-1000" in comps:
        g = cell[cell["comparison"] == "overlap-1000"]
        p = pair[pair["comparison"] == "overlap-1000"]
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
        axes[0].hist(p["mr"].to_numpy(dtype=np.float64), bins=20, range=(0, 1), color="gray")
        axes[0].set_title("Matching rate (overlap)")
        axes[0].set_xlabel("MR")
        axes[0].set_ylabel("count")
        bland_altman(axes[1], g["V_cell_A"], g["V_cell_B"], "V_cell Bland-Altman", "mean(V_cell)")
        bland_altman(axes[2], g["NCR_A"], g["NCR_B"], "NCR Bland-Altman", "mean(NCR)")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_overlap.png", dpi=200)
        plt.close(fig)

    # multiscale combined
    ms_comps = [c for c in comps if c in {"500vs1000", "2000vs1000"}]
    if ms_comps:
        fig, axes = plt.subplots(len(ms_comps), 3, figsize=(10.5, 3.2 * len(ms_comps)))
        if len(ms_comps) == 1:
            axes = np.asarray([axes])
        for i, comp in enumerate(ms_comps):
            g = cell[cell["comparison"] == comp]
            p = pair[pair["comparison"] == comp]
            axes[i, 0].hist(p["mr"].to_numpy(dtype=np.float64), bins=20, range=(0, 1), color="gray")
            axes[i, 0].set_title(f"MR ({comp})")
            axes[i, 0].set_xlabel("MR")
            axes[i, 0].set_ylabel("count")
            bland_altman(axes[i, 1], g["V_cell_A"], g["V_cell_B"], f"V_cell BA ({comp})", "mean(V_cell)")
            bland_altman(axes[i, 2], g["NCR_A"], g["NCR_B"], f"NCR BA ({comp})", "mean(NCR)")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_multiscale.png", dpi=200)
        plt.close(fig)

    # Violin + box plots (distribution summary)
    def _violin_box(ax, data_groups: List[np.ndarray], labels: List[str], title: str, ylabel: str):
        # Violin
        parts = ax.violinplot(data_groups, showmeans=False, showmedians=False, showextrema=False)
        for pc in parts.get("bodies", []):
            pc.set_facecolor("lightgray")
            pc.set_edgecolor("black")
            pc.set_alpha(0.8)
        # Box overlay
        ax.boxplot(
            data_groups,
            widths=0.18,
            patch_artist=True,
            showfliers=False,
            boxprops=dict(facecolor="white", edgecolor="black", linewidth=1),
            medianprops=dict(color="black", linewidth=1.2),
            whiskerprops=dict(color="black", linewidth=1),
            capprops=dict(color="black", linewidth=1),
        )
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    # Build common groups (only those present)
    present = [c for c in ["overlap-1000", "500vs1000", "2000vs1000"] if c in comps]
    if present:
        # MR (pair-level)
        mr_groups = [
            pair.loc[pair["comparison"] == c, "mr"].to_numpy(dtype=np.float64)
            if "mr" in pair.columns
            else np.array([], dtype=np.float64)
            for c in present
        ]
        # per-cell metrics
        abs_vrel_groups = [
            np.abs(cell.loc[cell["comparison"] == c, "V_cell_rel_diff"].to_numpy(dtype=np.float64))
            for c in present
        ]
        abs_dncr_groups = [
            np.abs(cell.loc[cell["comparison"] == c, "dNCR"].to_numpy(dtype=np.float64))
            for c in present
        ]
        dtheta_groups = [
            cell.loc[cell["comparison"] == c, "dtheta_deg"].to_numpy(dtype=np.float64)
            for c in present
        ]

        # Clean NaN/inf
        def _clean(x: np.ndarray) -> np.ndarray:
            x = np.asarray(x, dtype=np.float64)
            x = x[np.isfinite(x)]
            return x

        mr_groups = [_clean(g) for g in mr_groups]
        abs_vrel_groups = [_clean(g) for g in abs_vrel_groups]
        abs_dncr_groups = [_clean(g) for g in abs_dncr_groups]
        dtheta_groups = [_clean(g) for g in dtheta_groups]

        fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
        _violin_box(axes[0, 0], mr_groups, present, "Matching rate (MR)", "MR")
        axes[0, 0].set_ylim(0, 1)
        _violin_box(axes[0, 1], abs_vrel_groups, present, "|ΔV_cell_rel|", "|ΔV_cell_rel|")
        _violin_box(axes[1, 0], abs_dncr_groups, present, "|ΔNCR|", "|ΔNCR|")
        _violin_box(axes[1, 1], dtheta_groups, present, "Δθ (deg)", "deg")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_violin_box.png", dpi=200)
        plt.close(fig)

        head_specs: List[Tuple[str, bool, str]] = [
            ("dxdy_L2", False, "||Δ(dxdy)||_2"),
            ("d_logE_Q", False, "d_logE(Q)"),
            ("d_fro_Q", False, "||ΔQ||_F"),
            ("dz_cell_sp", True, "|Δz_cell| (sp)"),
            ("d_ratio_z_sp", True, "|Δ(z_cell-z_nuc)| (sp)"),
        ]
        available_head = [(c, a, t) for c, a, t in head_specs if c in cell.columns]
        if available_head:
            n_panels = len(available_head)
            ncols = 3
            nrows = int(math.ceil(n_panels / float(ncols)))
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 2.8 * nrows))
            axes_flat = np.atleast_1d(axes).ravel()
            for ax_idx, (col, take_abs, title) in enumerate(available_head):
                groups: List[np.ndarray] = []
                for c in present:
                    gcol = cell.loc[cell["comparison"] == c, col].to_numpy(dtype=np.float64)
                    if take_abs:
                        gcol = np.abs(gcol)
                    groups.append(_clean(gcol))
                _violin_box(axes_flat[ax_idx], groups, present, title, title)
            for j in range(len(available_head), axes_flat.size):
                axes_flat[j].set_axis_off()
            fig.tight_layout()
            fig.savefig(fig_dir / "fig_violin_heads.png", dpi=200)
            plt.close(fig)

    # qualitative placeholder (produced later when needed)
    summary = {
        "out_root": str(out_root),
        "table_csv": str(table_csv),
        "table_md": str(table_md),
        "fig_dir": str(fig_dir),
        "n_boot": int(cfg.n_boot),
        "seed": int(cfg.seed),
    }
    write_json(eval_dir / "report_summary.json", summary)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Aggregate stability metrics into Table 1 and figures")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

