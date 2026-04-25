from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .io import load_yaml, write_json


@dataclass
class PlotCfg:
    out_root: Path
    eval_dir: Path
    # heatmap grid
    grid_nx: int = 40
    grid_ny: int = 40


def _resolve_eval_dir(raw: Dict[str, Any]) -> Path:
    for k in ["stability_report", "stability_metrics", "stability_match", "stability_qualitative"]:
        if k in raw and isinstance(raw[k], dict) and raw[k].get("output_dir"):
            return Path(str(raw[k]["output_dir"])).expanduser().resolve()
    g = raw.get("stability_match", raw) or {}
    out_root = Path(str(g.get("out_root", raw.get("out_root", "")))).expanduser().resolve()
    return out_root / "Evaluation"


def _load_cfg(cfg_path: Path) -> PlotCfg:
    raw = load_yaml(cfg_path)
    g = raw.get("stability_match", raw) or {}
    out_root = Path(str(g.get("out_root", raw.get("out_root")))).expanduser().resolve()
    eval_dir = _resolve_eval_dir(raw)
    p = raw.get("stability_edge_plot", {}) or {}
    return PlotCfg(
        out_root=out_root,
        eval_dir=eval_dir,
        grid_nx=int(p.get("grid_nx", 40)),
        grid_ny=int(p.get("grid_ny", 40)),
    )


def _rolling_median(x: np.ndarray, y: np.ndarray, *, win: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]
    n = int(x.size)
    if n == 0:
        return x, y
    win = int(max(50, min(win, n)))
    xs: List[float] = []
    ys: List[float] = []
    step = max(1, win // 8)
    for i in range(0, n - win + 1, step):
        xx = x[i : i + win]
        yy = y[i : i + win]
        yy = yy[np.isfinite(yy)]
        if yy.size == 0:
            continue
        xs.append(float(np.median(xx)))
        ys.append(float(np.median(yy)))
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def run(cfg_path: Path) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    eval_dir = cfg.eval_dir
    edge_dir = eval_dir / "edge"
    fig_dir = edge_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    per_cell_edge = edge_dir / "per_cell_edge.parquet"
    if not per_cell_edge.is_file():
        raise FileNotFoundError(f"missing per_cell_edge.parquet, run edge_error first: {per_cell_edge}")
    df = pd.read_parquet(per_cell_edge)

    # Prepare metrics
    df = df.copy()
    df["abs_Vcell_rel"] = np.abs(df["V_cell_rel_diff"].to_numpy(dtype=np.float64))
    df["abs_dNCR"] = np.abs(df["dNCR"].to_numpy(dtype=np.float64))
    if "ddx" in df.columns and "abs_ddx" not in df.columns:
        df["abs_ddx"] = np.abs(df["ddx"].to_numpy(dtype=np.float64))
    if "ddy" in df.columns and "abs_ddy" not in df.columns:
        df["abs_ddy"] = np.abs(df["ddy"].to_numpy(dtype=np.float64))
    for c_abs, c_src in [
        ("abs_dz_cell_raw", "dz_cell_raw"),
        ("abs_dz_nuc_raw", "dz_nuc_raw"),
        ("abs_dz_cell_sp", "dz_cell_sp"),
        ("abs_dz_nuc_sp", "dz_nuc_sp"),
        ("abs_d_ratio_z_raw", "d_ratio_z_raw"),
        ("abs_d_ratio_z_sp", "d_ratio_z_sp"),
    ]:
        if c_src in df.columns and c_abs not in df.columns:
            df[c_abs] = np.abs(df[c_src].to_numpy(dtype=np.float64))

    def _edge_metric_specs(d: pd.DataFrame) -> List[Tuple[str, str]]:
        title_map: Dict[str, str] = {
            "abs_Vcell_rel": "|ΔV_cell_rel|",
            "abs_dNCR": "|ΔNCR|",
            "dtheta_deg": "Δθ (deg)",
            "dxdy_L2": "||Δ(dxdy)||_2",
            "d_logE_Q": "d_logE(Q)",
            "d_fro_Q": "||ΔQ||_F",
            "abs_ddx": "|ddx|",
            "abs_ddy": "|ddy|",
            "abs_dz_cell_raw": "|Δz_cell| (raw)",
            "abs_dz_nuc_raw": "|Δz_nuc| (raw)",
            "abs_dz_cell_sp": "|Δz_cell| (sp)",
            "abs_dz_nuc_sp": "|Δz_nuc| (sp)",
            "abs_d_ratio_z_raw": "|Δ(z_cell-z_nuc)| (raw)",
            "abs_d_ratio_z_sp": "|Δ(z_cell-z_nuc)| (sp)",
        }
        order = [
            "abs_Vcell_rel",
            "abs_dNCR",
            "dtheta_deg",
            "dxdy_L2",
            "d_logE_Q",
            "d_fro_Q",
            "abs_ddx",
            "abs_ddy",
            "abs_dz_cell_raw",
            "abs_dz_nuc_raw",
            "abs_dz_cell_sp",
            "abs_dz_nuc_sp",
            "abs_d_ratio_z_raw",
            "abs_d_ratio_z_sp",
        ]
        return [(m, title_map.get(m, m)) for m in order if m in d.columns]

    comps = sorted(df["comparison"].astype(str).unique().tolist())
    metrics = _edge_metric_specs(df)
    if not metrics:
        raise RuntimeError("no edge metric columns found in per_cell_edge")

    import matplotlib.pyplot as plt

    # Fig 1: binned trend (median + IQR)
    summ = pd.read_csv(edge_dir / "per_bin_summary.csv")
    fig, axes = plt.subplots(len(comps), len(metrics), figsize=(4.2 * len(metrics), 2.9 * max(1, len(comps))), squeeze=False)
    for i, comp in enumerate(comps):
        for j, (mcol, title) in enumerate(metrics):
            ax = axes[i, j]
            s = summ[(summ["comparison"] == comp) & (summ["metric"] == mcol)].copy()
            # keep edge_bin order by appearance in categorical labels
            if s.empty:
                ax.set_axis_off()
                continue
            x = np.arange(len(s))
            med = s["median"].to_numpy(dtype=float)
            q1 = s["q1"].to_numpy(dtype=float)
            q3 = s["q3"].to_numpy(dtype=float)
            ax.errorbar(x, med, yerr=[med - q1, q3 - med], fmt="o-", color="black", ecolor="black", elinewidth=1, capsize=2, markersize=3)
            ax.set_xticks(x)
            ax.set_xticklabels(s["edge_bin"].tolist(), rotation=0)
            ax.set_title(f"{comp}  {title}")
            ax.set_xlabel("d_edge bin (px)")
            ax.set_ylabel("median (IQR)")
    fig.tight_layout()
    out1 = fig_dir / "fig_edge_bin.png"
    fig.savefig(out1, dpi=200)
    plt.close(fig)

    # Fig 2: continuous rolling median trend
    fig, axes = plt.subplots(len(comps), len(metrics), figsize=(4.2 * len(metrics), 2.9 * max(1, len(comps))), squeeze=False)
    for i, comp in enumerate(comps):
        g = df[df["comparison"].astype(str) == comp]
        x = g["d_edge_px"].to_numpy(dtype=np.float64)
        for j, (mcol, title) in enumerate(metrics):
            y = g[mcol].to_numpy(dtype=np.float64)
            ax = axes[i, j]
            m = np.isfinite(x) & np.isfinite(y)
            xx = x[m]
            yy = y[m]
            ax.scatter(xx, yy, s=2, alpha=0.08, linewidths=0, c="black")
            xs, ys = _rolling_median(xx, yy, win=400)
            if xs.size:
                ax.plot(xs, ys, color="red", linewidth=1.5)
            ax.set_title(f"{comp}  {title}")
            ax.set_xlabel("d_edge (px)")
            ax.set_ylabel("error")
    fig.tight_layout()
    out2 = fig_dir / "fig_edge_trend.png"
    fig.savefig(out2, dpi=200)
    plt.close(fig)

    # Fig 3: spatial heatmap in O-local coordinates (median error per cell)
    # For each comparison and metric, build a grid in [0,1]x[0,1] of O-local coords.
    fig, axes = plt.subplots(len(comps), len(metrics), figsize=(4.2 * len(metrics), 3.2 * max(1, len(comps))), squeeze=False)
    for i, comp in enumerate(comps):
        g = df[df["comparison"].astype(str) == comp].copy()
        # local coords within O
        ox0 = g["O_c0"].to_numpy(dtype=np.float64)
        oy0 = g["O_r0"].to_numpy(dtype=np.float64)
        ox1 = g["O_c1"].to_numpy(dtype=np.float64)
        oy1 = g["O_r1"].to_numpy(dtype=np.float64)
        w = np.clip(ox1 - ox0, 1.0, np.inf)
        h = np.clip(oy1 - oy0, 1.0, np.inf)
        u = (g["abs_x"].to_numpy(dtype=np.float64) - ox0) / w
        v = (g["abs_y"].to_numpy(dtype=np.float64) - oy0) / h
        # bin indices
        xi = np.clip((u * cfg.grid_nx).astype(int), 0, cfg.grid_nx - 1)
        yi = np.clip((v * cfg.grid_ny).astype(int), 0, cfg.grid_ny - 1)
        for j, (mcol, title) in enumerate(metrics):
            ax = axes[i, j]
            val = g[mcol].to_numpy(dtype=np.float64)
            grid = [[[] for _ in range(cfg.grid_nx)] for _ in range(cfg.grid_ny)]
            for a, b, z in zip(yi.tolist(), xi.tolist(), val.tolist()):
                if not math.isfinite(float(z)):
                    continue
                grid[int(a)][int(b)].append(float(z))
            img = np.full((cfg.grid_ny, cfg.grid_nx), np.nan, dtype=np.float64)
            for yy in range(cfg.grid_ny):
                for xx in range(cfg.grid_nx):
                    if grid[yy][xx]:
                        img[yy, xx] = float(np.median(np.asarray(grid[yy][xx], dtype=np.float64)))
            im = ax.imshow(img, origin="upper", interpolation="nearest")
            ax.set_title(f"{comp}  {title}")
            ax.set_xlabel("O-local x")
            ax.set_ylabel("O-local y")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out3 = fig_dir / "fig_edge_heatmap.png"
    fig.savefig(out3, dpi=200)
    plt.close(fig)

    summary = {"fig_edge_bin": str(out1), "fig_edge_trend": str(out2), "fig_edge_heatmap": str(out3), "eval_dir": str(eval_dir)}
    write_json(edge_dir / "edge_plot_summary.json", summary)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Plot edge-error diagnostics (bin/trend/heatmap)")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

