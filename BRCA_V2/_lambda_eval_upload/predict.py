from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from .io import ensure_ellipsoid_layer_continuation_dirs, resolve_run_root
from .losses import build_L, build_Q
from .model import EllipsoidMPNN


def _select_index_for_predict(dirs, stage: str) -> pd.DataFrame:
    stage = str(stage).lower()
    if stage == "smoke":
        p = dirs.data / "index_smoke.parquet"
    else:
        p = dirs.data / "index_all.parquet"
    if not p.exists():
        fallback = dirs.data / "index_train.parquet"
        if fallback.exists():
            p = fallback
        else:
            raise FileNotFoundError(f"predict index file missing: {p}")
    return pd.read_parquet(p)


def _filter_predict_index_for_viz_only(
    dirs: Any, index_df: pd.DataFrame, zcfg: Dict[str, Any]
) -> pd.DataFrame:
    """Optionally restrict prediction rows to smoke patches only (faster before nucell viz)."""
    pcfg = zcfg.get("predict") or {}
    if not bool(pcfg.get("only_smoke_patches", False)):
        return index_df
    smoke_p = dirs.data / "index_smoke.parquet"
    if not smoke_p.exists():
        raise FileNotFoundError(f"predict.only_smoke_patches requires {smoke_p}")
    smoke_ids = set(pd.read_parquet(smoke_p)["patch_id"].astype(str).tolist())
    out = index_df[index_df["patch_id"].astype(str).isin(smoke_ids)].copy()
    if out.empty:
        raise RuntimeError("predict.only_smoke_patches produced empty index (no patch_id overlap)")
    return out.reset_index(drop=True)


def run_predict_ellipsoid_layer_continuation(cfg: Dict[str, Any], run_id: str, ckpt_path: str, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_ellipsoid_layer_continuation_dirs(run_root)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    stage = str(ckpt.get("stage", "full"))
    index_df = _select_index_for_predict(dirs, stage=stage)
    index_df = _filter_predict_index_for_viz_only(dirs, index_df, zcfg=cfg["ellipsoid_layer_continuation"])
    if index_df.empty:
        raise RuntimeError("empty predict index")

    zcfg = cfg["ellipsoid_layer_continuation"]
    mcfg = zcfg["model"]
    model = EllipsoidMPNN(
        in_dim=int(zcfg["directions_2d"]) + 2,
        edge_dim=3,
        hidden_dim=int(mcfg["hidden_dim"]),
        layers=int(mcfg["layers"]),
        dropout=float(mcfg["dropout"]),
    )
    model.load_state_dict(ckpt["model_state"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    pred_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, row in index_df.iterrows():
        s = np.load(Path(str(row["sample_path"])), allow_pickle=False)
        patch_id = str(s["patch_id"])
        xy = torch.tensor(s["xy"], dtype=torch.float32, device=device)
        rho2d = torch.tensor(s["rho2d"], dtype=torch.float32, device=device)
        edge_src = torch.tensor(s["edge_src"], dtype=torch.long, device=device)
        edge_dst = torch.tensor(s["edge_dst"], dtype=torch.long, device=device)
        edge_feat = torch.tensor(s["edge_feat"], dtype=torch.float32, device=device)

        x = torch.cat([xy, rho2d], dim=1)
        with torch.no_grad():
            out = model(x=x, edge_src=edge_src, edge_dst=edge_dst, edge_feat=edge_feat)
            dxdy = out["dxdy"]
            z_cell = out["z_cell_raw"]
            z_nuc = out["z_nuc_raw"]
            L = build_L(out["diag_raw"], out["off"], eps=float(mcfg.get("diag_eps", 1e-3)))
            Q = build_Q(L, eps=float(mcfg.get("q_eps", 1e-4)))

        xy_np = xy.detach().cpu().numpy()
        dxdy_np = dxdy.detach().cpu().numpy()
        z_cell_np = z_cell.detach().cpu().numpy()
        z_nuc_np = z_nuc.detach().cpu().numpy()
        L_np = L.detach().cpu().numpy()
        Q_np = Q.detach().cpu().numpy()
        label_id = s["label_id"].astype(np.int64)

        for j in range(xy_np.shape[0]):
            pred_rows.append(
                {
                    "patch_id": patch_id,
                    "cell_id": int(j),
                    "label_id": int(label_id[j]) if j < len(label_id) else int(j + 1),
                    "x_obs": float(xy_np[j, 0]),
                    "y_obs": float(xy_np[j, 1]),
                    "dx": float(dxdy_np[j, 0]),
                    "dy": float(dxdy_np[j, 1]),
                    "x_pred": float(xy_np[j, 0] + dxdy_np[j, 0]),
                    "y_pred": float(xy_np[j, 1] + dxdy_np[j, 1]),
                    "z_pred": float(z_cell_np[j]),
                    "z_cell_pred": float(z_cell_np[j]),
                    "z_nuc_pred": float(z_nuc_np[j]),
                    "l11": float(L_np[j, 0, 0]),
                    "l22": float(L_np[j, 1, 1]),
                    "l33": float(L_np[j, 2, 2]),
                    "l21": float(L_np[j, 1, 0]),
                    "l31": float(L_np[j, 2, 0]),
                    "l32": float(L_np[j, 2, 1]),
                    "q11": float(Q_np[j, 0, 0]),
                    "q12": float(Q_np[j, 0, 1]),
                    "q13": float(Q_np[j, 0, 2]),
                    "q22": float(Q_np[j, 1, 1]),
                    "q23": float(Q_np[j, 1, 2]),
                    "q33": float(Q_np[j, 2, 2]),
                }
            )
        if i < 3 or (i + 1) % 500 == 0:
            logger.info("predict layer_continuation patch %d/%d id=%s nodes=%d", i + 1, len(index_df), patch_id, xy_np.shape[0])

    pred_df = pd.DataFrame(pred_rows)
    out_parquet = dirs.predictions / "ellipsoid_layer_continuation_cells.parquet"
    out_csv = dirs.predictions / "ellipsoid_layer_continuation_cells.csv"
    pred_df.to_parquet(out_parquet, index=False)
    pred_df.to_csv(out_csv, index=False)

    summary = {
        "run_id": run_id,
        "ckpt_path": str(ckpt_path),
        "n_rows": int(len(pred_df)),
        "out_parquet": str(out_parquet),
        "out_csv": str(out_csv),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / "predict_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
