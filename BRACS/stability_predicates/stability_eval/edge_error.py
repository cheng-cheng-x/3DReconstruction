from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .io import ensure_cols, load_yaml, write_json


@dataclass
class EdgeCfg:
    out_root: Path
    eval_dir: Path
    # bins in pixels
    bins: Tuple[float, ...] = (0.0, 25.0, 50.0, 100.0, 200.0, float("inf"))


def _resolve_eval_dir(raw: Dict[str, Any]) -> Path:
    # Prefer explicitly set output_dir in the eval yaml.
    for k in ["stability_report", "stability_metrics", "stability_match", "stability_qualitative"]:
        if k in raw and isinstance(raw[k], dict) and raw[k].get("output_dir"):
            return Path(str(raw[k]["output_dir"])).expanduser().resolve()
    # Fallback: out_root/Evaluation from stability_match or top-level
    g = raw.get("stability_match", raw) or {}
    out_root = Path(str(g.get("out_root", raw.get("out_root", "")))).expanduser().resolve()
    return out_root / "Evaluation"


def _load_cfg(cfg_path: Path) -> EdgeCfg:
    raw = load_yaml(cfg_path)
    g = raw.get("stability_match", raw) or {}
    out_root = Path(str(g.get("out_root", raw.get("out_root")))).expanduser().resolve()
    eval_dir = _resolve_eval_dir(raw)
    return EdgeCfg(out_root=out_root, eval_dir=eval_dir)


def _comparison_from_row(kind: str, size_a: Any, size_b: Any) -> str:
    if str(kind) == "overlap":
        return "overlap-1000"
    try:
        return f"{int(size_a)}vs{int(size_b)}"
    except Exception:
        return str(kind)


def _edge_bin(d: np.ndarray, bins: Tuple[float, ...]) -> pd.Categorical:
    # bins: [0,25,50,100,200,inf] -> labels
    edges = list(bins)
    labels: List[str] = []
    for a, b in zip(edges[:-2], edges[1:-1]):
        labels.append(f"{int(a)}-{int(b)}")
    labels.append(f">{int(edges[-2])}")
    # use right=False => [a,b)
    return pd.cut(d, bins=edges, right=False, labels=labels, include_lowest=True, ordered=True)


def run(cfg_path: Path) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    eval_dir = cfg.eval_dir
    edge_dir = eval_dir / "edge"
    edge_dir.mkdir(parents=True, exist_ok=True)

    matches_p = eval_dir / "matches.parquet"
    per_cell_p = eval_dir / "per_cell_metrics.parquet"
    if not matches_p.is_file():
        raise FileNotFoundError(f"missing matches.parquet: {matches_p}")
    if not per_cell_p.is_file():
        raise FileNotFoundError(f"missing per_cell_metrics.parquet: {per_cell_p}")

    m = pd.read_parquet(matches_p)
    ensure_cols(
        m,
        [
            "pair_key",
            "kind",
            "window_id_A",
            "window_id_B",
            "node_idx_A",
            "node_idx_B",
            "abs_x",
            "abs_y",
            "O_r0",
            "O_c0",
            "O_r1",
            "O_c1",
            "size_A",
            "size_B",
        ],
        name="matches",
    )

    c = pd.read_parquet(per_cell_p)
    ensure_cols(
        c,
        ["pair_key", "kind", "window_id_A", "window_id_B", "node_idx_A", "node_idx_B", "V_cell_rel_diff", "dNCR", "dtheta_deg"],
        name="per_cell_metrics",
    )

    # join per-cell metrics with O geometry
    join_keys = ["pair_key", "kind", "window_id_A", "window_id_B", "node_idx_A", "node_idx_B"]
    j = c.merge(
        m[join_keys + ["abs_x", "abs_y", "O_r0", "O_c0", "O_r1", "O_c1", "size_A", "size_B"]],
        on=join_keys,
        how="left",
        validate="one_to_one",
    )
    # be robust to suffix collisions
    for base in ["O_r0", "O_c0", "O_r1", "O_c1", "abs_x", "abs_y", "size_A", "size_B"]:
        if base not in j.columns:
            if f"{base}_x" in j.columns:
                j = j.rename(columns={f"{base}_x": base})
            elif f"{base}_y" in j.columns:
                j = j.rename(columns={f"{base}_y": base})

    if j[["O_r0", "O_c0", "O_r1", "O_c1"]].isna().any().any():
        miss = j[j["O_r0"].isna()][["pair_key", "window_id_A", "node_idx_A"]].head(5).to_dict(orient="records")
        raise RuntimeError(f"missing O geometry after join (example): {miss}")

    ax = j["abs_x"].to_numpy(dtype=np.float64)
    ay = j["abs_y"].to_numpy(dtype=np.float64)
    r0 = j["O_r0"].to_numpy(dtype=np.float64)
    c0 = j["O_c0"].to_numpy(dtype=np.float64)
    r1 = j["O_r1"].to_numpy(dtype=np.float64)
    c1 = j["O_c1"].to_numpy(dtype=np.float64)

    d_edge = np.minimum.reduce([ax - c0, c1 - ax, ay - r0, r1 - ay]).astype(np.float32)
    j["d_edge_px"] = d_edge
    j["edge_bin"] = _edge_bin(j["d_edge_px"].to_numpy(dtype=np.float64), cfg.bins)
    j["comparison"] = [
        _comparison_from_row(k, sa, sb)
        for k, sa, sb in zip(j["kind"].astype(str).tolist(), j["size_A"].tolist(), j["size_B"].tolist())
    ]
    j["abs_Vcell_rel"] = np.abs(j["V_cell_rel_diff"].to_numpy(dtype=np.float64)).astype(np.float32)
    j["abs_dNCR"] = np.abs(j["dNCR"].to_numpy(dtype=np.float64)).astype(np.float32)
    if "ddx" in j.columns:
        j["abs_ddx"] = np.abs(j["ddx"].to_numpy(dtype=np.float64)).astype(np.float32)
    if "ddy" in j.columns:
        j["abs_ddy"] = np.abs(j["ddy"].to_numpy(dtype=np.float64)).astype(np.float32)
    for c_abs, c_src in [
        ("abs_dz_cell_raw", "dz_cell_raw"),
        ("abs_dz_nuc_raw", "dz_nuc_raw"),
        ("abs_dz_cell_sp", "dz_cell_sp"),
        ("abs_dz_nuc_sp", "dz_nuc_sp"),
        ("abs_d_ratio_z_raw", "d_ratio_z_raw"),
        ("abs_d_ratio_z_sp", "d_ratio_z_sp"),
    ]:
        if c_src in j.columns:
            j[c_abs] = np.abs(j[c_src].to_numpy(dtype=np.float64)).astype(np.float32)

    # sanity: d_edge should be >=0; if negative, keep but flag
    n_neg = int((j["d_edge_px"].to_numpy(dtype=np.float64) < -1e-3).sum())

    out_parquet = edge_dir / "per_cell_edge.parquet"
    j.to_parquet(out_parquet, index=False)

    def _med_iqr(x: np.ndarray) -> Tuple[float, float, float]:
        x = np.asarray(x, dtype=np.float64)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return (float("nan"), float("nan"), float("nan"))
        q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
        return float(med), float(q1), float(q3)

    def _per_bin_metrics(df: pd.DataFrame) -> List[str]:
        names: List[str] = []
        for m in ["abs_Vcell_rel", "abs_dNCR", "dtheta_deg"]:
            if m in df.columns:
                names.append(m)
        for m in [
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
        ]:
            if m in df.columns and m not in names:
                names.append(m)
        return names

    rows: List[Dict[str, Any]] = []
    bin_metrics = _per_bin_metrics(j)
    for (comp, eb), g in j.groupby(["comparison", "edge_bin"], dropna=False, observed=False):
        for metric in bin_metrics:
            med, q1, q3 = _med_iqr(g[metric].to_numpy(dtype=np.float64))
            rows.append(
                {
                    "comparison": str(comp),
                    "edge_bin": str(eb),
                    "metric": metric,
                    "n": int(g.shape[0]),
                    "median": med,
                    "q1": q1,
                    "q3": q3,
                }
            )
    summary_csv = edge_dir / "per_bin_summary.csv"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)

    summary = {
        "eval_dir": str(eval_dir),
        "out_parquet": str(out_parquet),
        "summary_csv": str(summary_csv),
        "n_rows": int(j.shape[0]),
        "n_neg_d_edge": int(n_neg),
        "bins_px": list(cfg.bins),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(edge_dir / "edge_join_summary.json", summary)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Compute d_edge to overlap boundary and bin per-cell errors")
    p.add_argument("-c", "--config", type=str, required=True, help="eval yaml (same as stability_eval configs)")
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

