from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .io import load_yaml, write_json


@dataclass
class StatCfg:
    out_root: Path
    eval_dir: Path
    edge_thr: float = 25.0
    center_thr: float = 200.0
    center_quantile_fallback: float = 0.80


def _resolve_eval_dir(raw: Dict[str, Any]) -> Path:
    for k in ["stability_report", "stability_metrics", "stability_match", "stability_qualitative"]:
        if k in raw and isinstance(raw[k], dict) and raw[k].get("output_dir"):
            return Path(str(raw[k]["output_dir"])).expanduser().resolve()
    g = raw.get("stability_match", raw) or {}
    out_root = Path(str(g.get("out_root", raw.get("out_root", "")))).expanduser().resolve()
    return out_root / "Evaluation"


def _load_cfg(cfg_path: Path) -> StatCfg:
    raw = load_yaml(cfg_path)
    g = raw.get("stability_match", raw) or {}
    out_root = Path(str(g.get("out_root", raw.get("out_root")))).expanduser().resolve()
    eval_dir = _resolve_eval_dir(raw)
    p = raw.get("stability_edge_stats", {}) or {}
    return StatCfg(
        out_root=out_root,
        eval_dir=eval_dir,
        edge_thr=float(p.get("edge_thr", 25.0)),
        center_thr=float(p.get("center_thr", 200.0)),
        center_quantile_fallback=float(p.get("center_quantile_fallback", 0.80)),
    )


def _median_iqr(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"median": float("nan"), "q1": float("nan"), "q3": float("nan"), "n": 0}
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3), "n": int(x.size)}


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta: P(x>y) - P(x<y). O(n*m) but fine for moderate sizes; we subsample if huge."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return float("nan")
    # subsample to cap cost
    cap = 2000
    rng = np.random.default_rng(0)
    if x.size > cap:
        x = rng.choice(x, size=cap, replace=False)
    if y.size > cap:
        y = rng.choice(y, size=cap, replace=False)
    # broadcasting compare
    gt = float(np.sum(x[:, None] > y[None, :]))
    lt = float(np.sum(x[:, None] < y[None, :]))
    denom = float(x.size) * float(y.size)
    return float((gt - lt) / denom) if denom > 0 else float("nan")


def mannwhitney_p(x: np.ndarray, y: np.ndarray) -> float:
    try:
        from scipy.stats import mannwhitneyu  # type: ignore

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        x = x[np.isfinite(x)]
        y = y[np.isfinite(y)]
        if x.size < 10 or y.size < 10:
            return float("nan")
        return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def run(cfg_path: Path) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    edge_dir = cfg.eval_dir / "edge"
    per_cell_edge = edge_dir / "per_cell_edge.parquet"
    if not per_cell_edge.is_file():
        raise FileNotFoundError(f"missing per_cell_edge.parquet: {per_cell_edge}")
    df = pd.read_parquet(per_cell_edge)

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

    def _edge_metrics_order() -> List[str]:
        return [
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

    comps = sorted(df["comparison"].astype(str).unique().tolist())
    metrics = [m for m in _edge_metrics_order() if m in df.columns]
    if not metrics:
        raise RuntimeError("no edge metric columns in per_cell_edge")
    out: Dict[str, Any] = {"eval_dir": str(cfg.eval_dir), "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "comparisons": {}}

    for comp in comps:
        g = df[df["comparison"].astype(str) == comp]
        d = g["d_edge_px"].to_numpy(dtype=np.float64)
        d = d[np.isfinite(d)]
        center_thr = float(cfg.center_thr)
        # fallback if too few >= center_thr
        if np.isfinite(center_thr):
            n_center = int(np.sum(g["d_edge_px"].to_numpy(dtype=np.float64) >= center_thr))
        else:
            n_center = 0
        if n_center < 100:
            q = float(np.quantile(d, float(cfg.center_quantile_fallback))) if d.size else float("nan")
            if math.isfinite(q):
                center_thr = float(q)

        edge_mask = g["d_edge_px"].to_numpy(dtype=np.float64) <= float(cfg.edge_thr)
        center_mask = g["d_edge_px"].to_numpy(dtype=np.float64) >= float(center_thr)

        comp_out: Dict[str, Any] = {
            "edge_thr_px": float(cfg.edge_thr),
            "center_thr_px": float(center_thr),
            "n_edge": int(np.sum(edge_mask)),
            "n_center": int(np.sum(center_mask)),
        }

        for m in metrics:
            x = g.loc[edge_mask, m].to_numpy(dtype=np.float64)
            y = g.loc[center_mask, m].to_numpy(dtype=np.float64)
            comp_out[m] = {
                "edge": _median_iqr(x),
                "center": _median_iqr(y),
                "cliffs_delta": cliffs_delta(x, y),
                "mannwhitney_p": mannwhitney_p(x, y),
            }

        out["comparisons"][comp] = comp_out

    write_json(edge_dir / "edge_stats_summary.json", out)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Edge vs center effect-size summary")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

