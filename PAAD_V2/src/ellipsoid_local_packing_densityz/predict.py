from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from .io import ensure_ellipsoid_local_packing_densityz_dirs, resolve_run_root
from .losses import build_L, build_Q, get_z_upper_bound
from .model import EllipsoidMPNN


def _predict_densityz_debug(xy_np: np.ndarray, edge_src_np: np.ndarray, edge_dst_np: np.ndarray, q_np: np.ndarray, cfg: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dcfg = cfg.get("densityz", {})
    eps = float(dcfg.get("eps", 1e-6))
    n = int(xy_np.shape[0])
    if n <= 0:
        z = np.zeros((0,), dtype=np.float32)
        return z, z, z

    k_default = int(dcfg.get("k", int(cfg.get("graph_k", 8))))
    if edge_src_np.size == 0:
        density2d = np.full((n,), float(max(1, k_default)), dtype=np.float32)
    else:
        d = np.sqrt(np.sum((xy_np[edge_dst_np] - xy_np[edge_src_np]) ** 2, axis=1) + eps).astype(np.float32)
        sum_d = np.zeros((n,), dtype=np.float32)
        cnt = np.zeros((n,), dtype=np.float32)
        np.add.at(sum_d, edge_src_np, d)
        np.add.at(cnt, edge_src_np, 1.0)
        mean_d = sum_d / np.maximum(cnt, 1.0)
        area = np.pi * np.maximum(mean_d, eps) ** 2
        density2d = cnt / np.maximum(area, eps)

    alpha = float(dcfg.get("map_alpha", 0.8))
    beta = float(dcfg.get("map_beta", 0.0))
    occ_min = float(dcfg.get("occ_min", 0.25))
    occ_max = float(dcfg.get("occ_max", 2.0))
    h_occ = occ_min + (occ_max - occ_min) * np.exp(-alpha * np.maximum(density2d, 0.0))
    h_occ = np.clip(h_occ + beta, occ_min, occ_max).astype(np.float32)

    evals = np.linalg.eigvalsh(q_np).astype(np.float32)
    evals = np.clip(evals, eps, None)
    axes = 1.0 / np.sqrt(evals)
    h_pred = 2.0 * np.min(axes, axis=1)
    return density2d.astype(np.float32), h_occ.astype(np.float32), h_pred.astype(np.float32)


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


def run_predict_ellipsoid_local_packing_densityz(cfg: Dict[str, Any], run_id: str, ckpt_path: str, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_ellipsoid_local_packing_densityz_dirs(run_root)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    stage = str(ckpt.get("stage", "full"))
    index_df = _select_index_for_predict(dirs, stage=stage)
    if index_df.empty:
        raise RuntimeError("empty predict index")

    zcfg = cfg["ellipsoid_local_packing_densityz"]
    mcfg = zcfg["model"]
    z_max = get_z_upper_bound(zcfg)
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
            z_cell = float(z_max) * torch.sigmoid(out["z_cell_raw"])
            z_nuc = out["z_nuc_raw"]
            L = build_L(out["diag_raw"], out["off"], eps=float(mcfg.get("diag_eps", 1e-3)))
            Q = build_Q(L, eps=float(mcfg.get("q_eps", 1e-4)))

        xy_np = xy.detach().cpu().numpy()
        dxdy_np = dxdy.detach().cpu().numpy()
        z_cell_np = z_cell.detach().cpu().numpy()
        z_nuc_np = z_nuc.detach().cpu().numpy()
        L_np = L.detach().cpu().numpy()
        Q_np = Q.detach().cpu().numpy()
        density2d_np, h_occ_np, h_pred_np = _predict_densityz_debug(
            xy_np=xy_np,
            edge_src_np=s["edge_src"].astype(np.int64),
            edge_dst_np=s["edge_dst"].astype(np.int64),
            q_np=Q_np,
            cfg=zcfg,
        )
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
                    "density2d": float(density2d_np[j]),
                    "h_occ": float(h_occ_np[j]),
                    "h_pred_proxy": float(h_pred_np[j]),
                }
            )
        if i < 3 or (i + 1) % 500 == 0:
            logger.info("predict local_packing_densityz patch %d/%d id=%s nodes=%d", i + 1, len(index_df), patch_id, xy_np.shape[0])

    pred_df = pd.DataFrame(pred_rows)
    out_parquet = dirs.predictions / "ellipsoid_local_packing_densityz_cells.parquet"
    out_csv = dirs.predictions / "ellipsoid_local_packing_densityz_cells.csv"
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
