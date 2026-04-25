from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .io import ensure_cols, load_yaml, resolve_latest_run_file, write_json


@dataclass
class MetricsCfg:
    out_root: Path
    graph_index_parquet: Path
    pred_index_parquet: Path
    matches_parquet: Path
    output_dir: Optional[Path] = None
    diag_eps: float = 1.0e-3
    ncr_definition: str = "strict"
    drop_degenerate: bool = True
    num_workers: int = 16


def _load_cfg(cfg_path: Path) -> MetricsCfg:
    raw = load_yaml(cfg_path)
    g = raw.get("stability_metrics", raw) or {}
    out_root = Path(g["out_root"]).expanduser().resolve()
    output_dir = g.get("output_dir", None)
    output_dir_p = Path(str(output_dir)).expanduser().resolve() if output_dir else None

    graph_index = Path(str(g["graph_index_parquet"])).expanduser().resolve()
    if "<RUN_ID>" in str(graph_index):
        graph_index = resolve_latest_run_file(base_dir=out_root / "meta" / "build_graph_windows", filename="graph_windows_index_all.parquet")

    pred_index = Path(str(g["pred_index_parquet"])).expanduser().resolve()
    if "<RUN_ID>" in str(pred_index):
        pred_index = resolve_latest_run_file(base_dir=out_root / "meta" / "model_pred_elc_irg_windows", filename="pred_index_all.parquet")

    matches = Path(str(g.get("matches_parquet", out_root / "Evaluation" / "matches.parquet"))).expanduser().resolve()
    if not matches.is_file():
        matches = out_root / "Evaluation" / "matches.parquet"

    return MetricsCfg(
        out_root=out_root,
        graph_index_parquet=graph_index,
        pred_index_parquet=pred_index,
        matches_parquet=matches,
        output_dir=output_dir_p,
        diag_eps=float(g.get("diag_eps", 1.0e-3)),
        ncr_definition=str(g.get("ncr_definition", "strict")),
        drop_degenerate=bool(g.get("drop_degenerate", True)),
        num_workers=int(g.get("num_workers", 16)),
    )


def _softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def _q_from_diag_off(diag_raw: np.ndarray, off: np.ndarray, *, diag_eps: float) -> np.ndarray:
    diag_raw = np.asarray(diag_raw, dtype=np.float64)
    off = np.asarray(off, dtype=np.float64)
    n = int(diag_raw.shape[0])
    d = _softplus(diag_raw) + float(diag_eps)
    L = np.zeros((n, 3, 3), dtype=np.float64)
    L[:, 0, 0] = d[:, 0]
    L[:, 1, 1] = d[:, 1]
    L[:, 2, 2] = d[:, 2]
    L[:, 1, 0] = off[:, 0]
    L[:, 2, 0] = off[:, 1]
    L[:, 2, 1] = off[:, 2]
    Q = L @ np.transpose(L, (0, 2, 1))
    Q[:, 0, 0] += float(diag_eps)
    Q[:, 1, 1] += float(diag_eps)
    Q[:, 2, 2] += float(diag_eps)
    return Q


def _axes_from_q(Q: np.ndarray) -> np.ndarray:
    evals = np.linalg.eigvalsh(Q)
    evals = np.clip(evals, 1e-9, np.inf)
    axes = evals ** (-0.5)
    axes = np.sort(axes, axis=1)[:, ::-1]
    return axes.astype(np.float32)


def _principal_axis_from_q(Q: np.ndarray) -> np.ndarray:
    # axes are 1/sqrt(evals), so the longest axis corresponds to smallest eigenvalue.
    evals, evecs = np.linalg.eigh(Q)
    v = evecs[:, :, 0]
    # normalize
    n = np.linalg.norm(v, axis=1, keepdims=True)
    v = v / np.clip(n, 1e-9, np.inf)
    return v.astype(np.float32)


def _logm_spd_3x3(Q: np.ndarray) -> np.ndarray:
    """Matrix log for 3x3 SPD via eigen decomposition (avoids SciPy)."""
    Q = np.asarray(Q, dtype=np.float64)
    w, V = np.linalg.eigh(Q)
    logw = np.log(np.clip(w, 1e-12, np.inf))
    return (V * logw[None, :]) @ V.T


def _d_log_euclidean_q(QA: np.ndarray, QB: np.ndarray) -> float:
    LA = _logm_spd_3x3(QA)
    LB = _logm_spd_3x3(QB)
    return float(np.linalg.norm(LA - LB, "fro"))


def _d_fro_q(QA: np.ndarray, QB: np.ndarray) -> float:
    return float(np.linalg.norm(QA - QB, "fro"))


def _sp_s(x: float) -> float:
    return float(_softplus(np.asarray([float(x)], dtype=np.float64))[0])


def _safe_d_log_euclidean_pair(QA: np.ndarray, QB: np.ndarray) -> float:
    QA = np.asarray(QA, dtype=np.float64)
    QB = np.asarray(QB, dtype=np.float64)
    if not (np.all(np.isfinite(QA)) and np.all(np.isfinite(QB))):
        return float("nan")
    try:
        return _d_log_euclidean_q(QA, QB)
    except Exception:
        return float("nan")


def _safe_d_fro_pair(QA: np.ndarray, QB: np.ndarray) -> float:
    QA = np.asarray(QA, dtype=np.float64)
    QB = np.asarray(QB, dtype=np.float64)
    if not (np.all(np.isfinite(QA)) and np.all(np.isfinite(QB))):
        return float("nan")
    return _d_fro_q(QA, QB)


def _a2d_from_rho(rho2d: np.ndarray) -> np.ndarray:
    rho2d = np.asarray(rho2d, dtype=np.float64)
    m = int(rho2d.shape[1]) if rho2d.ndim == 2 else 1
    m = max(m, 1)
    dtheta = (2.0 * math.pi) / float(m)
    return (0.5 * dtheta * np.sum(rho2d * rho2d, axis=1)).astype(np.float32)


def _vols_from_sample_and_pred(sample_path: Path, pred_path: Path, *, diag_eps: float, ncr_definition: str, drop_degenerate: bool) -> Dict[str, Any]:
    z = np.load(sample_path, allow_pickle=False)
    p = np.load(pred_path, allow_pickle=False)
    rho2d = z["rho2d"].astype(np.float32)
    diag_raw = p["diag_raw"].astype(np.float32)
    off = p["off"].astype(np.float32)
    dxdy = p["dxdy"].astype(np.float32)
    z_cell_raw = p["z_cell_raw"].astype(np.float32).reshape(-1)
    z_nuc_raw = p["z_nuc_raw"].astype(np.float32).reshape(-1)
    if diag_raw.shape[0] != rho2d.shape[0]:
        raise ValueError(f"n_nodes mismatch sample={rho2d.shape[0]} pred={diag_raw.shape[0]}")
    if dxdy.shape[0] != rho2d.shape[0] or z_cell_raw.shape[0] != rho2d.shape[0]:
        raise ValueError("n_nodes mismatch pred heads vs sample")

    a2d = _a2d_from_rho(rho2d)
    mean_rho = np.mean(rho2d.astype(np.float64), axis=1).astype(np.float32)
    v_nuc = ((4.0 / 3.0) * math.pi * mean_rho * a2d).astype(np.float32)

    Q = _q_from_diag_off(diag_raw, off, diag_eps=float(diag_eps))
    axes = _axes_from_q(Q)
    v_cell = ((4.0 / 3.0) * math.pi * axes[:, 0] * axes[:, 1] * axes[:, 2]).astype(np.float32)
    v_cyto = (v_cell - v_nuc).astype(np.float32)
    deg = v_cyto <= 1e-6
    if str(ncr_definition).strip().lower() in {"strict", "nc", "n:c", "ncr"}:
        ncr = np.where(~deg, v_nuc / np.clip(v_cyto, 1e-9, np.inf), np.nan).astype(np.float32)
    else:
        # fallback: eta
        eta = (v_nuc / np.clip(v_cell, 1e-9, np.inf)).astype(np.float32)
        ncr = eta
    keep = (~deg) if bool(drop_degenerate) else np.ones_like(deg, dtype=bool)
    v_principal = _principal_axis_from_q(Q)
    return {
        "v_cell": v_cell,
        "v_nuc": v_nuc,
        "v_cyto": v_cyto,
        "ncr": ncr,
        "degenerate": deg,
        "keep": keep,
        "v_principal": v_principal,
        "dxdy": dxdy,
        "z_cell_raw": z_cell_raw,
        "z_nuc_raw": z_nuc_raw,
        "Q": Q.astype(np.float64),
    }


def _worker_load_window(args):
    wid, sp, pp, diag_eps, ncr_definition, drop_degenerate = args
    d = _vols_from_sample_and_pred(
        Path(str(sp)).resolve(),
        Path(str(pp)).resolve(),
        diag_eps=float(diag_eps),
        ncr_definition=str(ncr_definition),
        drop_degenerate=bool(drop_degenerate),
    )
    return str(wid), d


def run(cfg_path: Path) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    out_root = cfg.out_root
    eval_dir = cfg.output_dir if cfg.output_dir is not None else (out_root / "Evaluation")
    eval_dir.mkdir(parents=True, exist_ok=True)

    mdf = pd.read_parquet(cfg.matches_parquet)
    ensure_cols(mdf, ["window_id_A", "window_id_B", "node_idx_A", "node_idx_B", "pair_key", "kind"], name="matches")

    gidx = pd.read_parquet(cfg.graph_index_parquet)
    ensure_cols(gidx, ["window_id", "sample_path"], name="graph_index")
    gidx = gidx.copy()
    gidx["window_id"] = gidx["window_id"].astype(str)
    g_map = dict(zip(gidx["window_id"].tolist(), gidx["sample_path"].astype(str).tolist()))

    pidx = pd.read_parquet(cfg.pred_index_parquet)
    ensure_cols(pidx, ["window_id", "pred_path"], name="pred_index")
    pidx = pidx.copy()
    pidx["window_id"] = pidx["window_id"].astype(str)
    p_map = dict(zip(pidx["window_id"].tolist(), pidx["pred_path"].astype(str).tolist()))

    # Collect unique windows involved
    win_ids = sorted(set(mdf["window_id_A"].astype(str).tolist()) | set(mdf["window_id_B"].astype(str).tolist()))
    missing_g = [w for w in win_ids if w not in g_map]
    missing_p = [w for w in win_ids if w not in p_map]
    if missing_g:
        raise RuntimeError(f"missing graph sample for windows (example): {missing_g[:5]}")
    if missing_p:
        raise RuntimeError(f"missing predicate for windows (example): {missing_p[:5]}")

    # Preload per-window arrays in parallel
    from concurrent.futures import ProcessPoolExecutor, as_completed

    t0 = time.perf_counter()
    store: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=int(cfg.num_workers)) as ex:
        futs = [
            ex.submit(
                _worker_load_window,
                (wid, g_map[wid], p_map[wid], float(cfg.diag_eps), str(cfg.ncr_definition), bool(cfg.drop_degenerate)),
            )
            for wid in win_ids
        ]
        for fut in as_completed(futs):
            wid, d = fut.result()
            store[str(wid)] = d

    # Compute per-match metrics
    rows: List[Dict[str, Any]] = []
    n_drop = 0
    n_dloge_nan = 0
    for r in mdf.to_dict(orient="records"):
        wa = str(r["window_id_A"])
        wb = str(r["window_id_B"])
        ia = int(r["node_idx_A"])
        ib = int(r["node_idx_B"])
        da = store[wa]
        db = store[wb]
        # Degenerate handling (drop if either side degenerate when drop_degenerate)
        if bool(cfg.drop_degenerate) and ((not bool(da["keep"][ia])) or (not bool(db["keep"][ib]))):
            n_drop += 1
            continue

        va = float(da["v_cell"][ia])
        vb = float(db["v_cell"][ib])
        vrel = (va - vb) / max((va + vb) / 2.0, 1e-9)
        ncr_a = float(da["ncr"][ia])
        ncr_b = float(db["ncr"][ib])
        dncr = ncr_a - ncr_b

        pa = da["v_principal"][ia].astype(np.float64)
        pb = db["v_principal"][ib].astype(np.float64)
        dot = float(abs(np.dot(pa, pb)))
        dot = min(max(dot, -1.0), 1.0)
        dtheta = float(math.degrees(math.acos(dot)))

        zc_a = float(da["z_cell_raw"][ia])
        zc_b = float(db["z_cell_raw"][ib])
        zn_a = float(da["z_nuc_raw"][ia])
        zn_b = float(db["z_nuc_raw"][ib])
        dz_cell_raw = zc_a - zc_b
        dz_nuc_raw = zn_a - zn_b
        dz_cell_sp = _sp_s(zc_a) - _sp_s(zc_b)
        dz_nuc_sp = _sp_s(zn_a) - _sp_s(zn_b)
        ratio_raw_a = zc_a - zn_a
        ratio_raw_b = zc_b - zn_b
        d_ratio_z_raw = float(ratio_raw_a - ratio_raw_b)
        ratio_sp_a = _sp_s(zc_a) - _sp_s(zn_a)
        ratio_sp_b = _sp_s(zc_b) - _sp_s(zn_b)
        d_ratio_z_sp = float(ratio_sp_a - ratio_sp_b)

        a = da["dxdy"][ia].astype(np.float64)
        b = db["dxdy"][ib].astype(np.float64)
        ddx = float(a[0] - b[0])
        ddy = float(a[1] - b[1])
        dxdy_L2 = float(math.hypot(ddx, ddy))

        QA = da["Q"][ia]
        QB = db["Q"][ib]
        d_logE_Q = _safe_d_log_euclidean_pair(QA, QB)
        d_fro_Q = _safe_d_fro_pair(QA, QB)
        if not math.isfinite(d_logE_Q):
            n_dloge_nan += 1

        rows.append(
            {
                **{k: r.get(k) for k in r.keys()},
                "V_cell_A": float(va),
                "V_cell_B": float(vb),
                "V_cell_rel_diff": float(vrel),
                "NCR_A": float(ncr_a),
                "NCR_B": float(ncr_b),
                "dNCR": float(dncr),
                "dtheta_deg": float(dtheta),
                "ddx": ddx,
                "ddy": ddy,
                "dxdy_L2": dxdy_L2,
                "dz_cell_raw": float(dz_cell_raw),
                "dz_nuc_raw": float(dz_nuc_raw),
                "dz_cell_sp": float(dz_cell_sp),
                "dz_nuc_sp": float(dz_nuc_sp),
                "d_ratio_z_raw": d_ratio_z_raw,
                "d_ratio_z_sp": d_ratio_z_sp,
                "d_logE_Q": d_logE_Q,
                "d_fro_Q": d_fro_Q,
            }
        )

    per_cell = pd.DataFrame(rows)
    per_cell_pq = eval_dir / "per_cell_metrics.parquet"
    per_cell.to_parquet(per_cell_pq, index=False)

    # Pair-level summary: use pair_match_summary if present, else compute here.
    pair_summary_path = eval_dir / "pair_match_summary.parquet"
    if pair_summary_path.is_file():
        pair_df = pd.read_parquet(pair_summary_path)
    else:
        # fallback from matches
        pair_df = (
            mdf.groupby(["pair_key", "kind"], as_index=False)
            .agg(n_matched=("pair_key", "size"), n_A_in_O=("n_A_in_O", "max"), n_B_in_O=("n_B_in_O", "max"))
        )
        pair_df["mr"] = pair_df["n_matched"] / pair_df[["n_A_in_O", "n_B_in_O"]].max(axis=1).clip(lower=1)

    # Add per-pair median metrics
    if not per_cell.empty:
        def _nm(x: Any, *, abs_val: bool = False) -> float:
            a = np.asarray(x, dtype=np.float64)
            if abs_val:
                a = np.abs(a)
            return float(np.nanmedian(a))

        agg = per_cell.groupby(["pair_key", "kind"], as_index=False).agg(
            med_abs_Vrel=("V_cell_rel_diff", lambda x: _nm(x, abs_val=True)),
            med_abs_dNCR=("dNCR", lambda x: _nm(x, abs_val=True)),
            med_dtheta=("dtheta_deg", lambda x: _nm(x, abs_val=False)),
            med_dxdy_L2=("dxdy_L2", lambda x: _nm(x, abs_val=False)),
            med_abs_ddx=("ddx", lambda x: _nm(x, abs_val=True)),
            med_abs_ddy=("ddy", lambda x: _nm(x, abs_val=True)),
            med_d_logE_Q=("d_logE_Q", lambda x: _nm(x, abs_val=False)),
            med_d_fro_Q=("d_fro_Q", lambda x: _nm(x, abs_val=False)),
            med_abs_dz_cell_raw=("dz_cell_raw", lambda x: _nm(x, abs_val=True)),
            med_abs_dz_nuc_raw=("dz_nuc_raw", lambda x: _nm(x, abs_val=True)),
            med_abs_dz_cell_sp=("dz_cell_sp", lambda x: _nm(x, abs_val=True)),
            med_abs_dz_nuc_sp=("dz_nuc_sp", lambda x: _nm(x, abs_val=True)),
            med_abs_d_ratio_z_raw=("d_ratio_z_raw", lambda x: _nm(x, abs_val=True)),
            med_abs_d_ratio_z_sp=("d_ratio_z_sp", lambda x: _nm(x, abs_val=True)),
            n_cells=("pair_key", "size"),
        )
        pair_df = pair_df.merge(agg, on=["pair_key", "kind"], how="left", validate="one_to_one")

    per_pair_pq = eval_dir / "per_pair_metrics.parquet"
    pair_df.to_parquet(per_pair_pq, index=False)

    elapsed = time.perf_counter() - t0
    summary = {
        "out_root": str(out_root),
        "graph_index_parquet": str(cfg.graph_index_parquet),
        "pred_index_parquet": str(cfg.pred_index_parquet),
        "matches_parquet": str(cfg.matches_parquet),
        "per_cell_parquet": str(per_cell_pq),
        "per_pair_parquet": str(per_pair_pq),
        "n_matches_in": int(len(mdf)),
        "n_matches_used": int(len(per_cell)),
        "n_matches_dropped_degenerate": int(n_drop),
        "n_d_logE_Q_nonfinite": int(n_dloge_nan),
        "elapsed_s": round(float(elapsed), 3),
        "cfg": {
            "diag_eps": float(cfg.diag_eps),
            "ncr_definition": str(cfg.ncr_definition),
            "drop_degenerate": bool(cfg.drop_degenerate),
        },
    }
    write_json(eval_dir / "metrics_summary.json", summary)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Compute per-cell and per-pair stability metrics")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

