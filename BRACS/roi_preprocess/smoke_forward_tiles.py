"""Smoke: load a few BRACS tile .npz + elc_iso_radius_grow checkpoint, run EllipsoidMPNN forward."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

# 训练代码中的合并逻辑（与 train.merge_samples_for_batch 一致）
def _merge_one_sample(
    xy: np.ndarray,
    rho2d: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_feat: np.ndarray,
    mask_area: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    xy_t = torch.from_numpy(xy.astype(np.float32)).to(device)
    rho_t = torch.from_numpy(rho2d.astype(np.float32)).to(device)
    x = torch.cat([xy_t, rho_t], dim=1)
    es = torch.from_numpy(edge_src.astype(np.int64)).to(device)
    ed = torch.from_numpy(edge_dst.astype(np.int64)).to(device)
    ef = torch.from_numpy(edge_feat.astype(np.float32)).to(device)
    _ = torch.from_numpy(mask_area.astype(np.float32)).to(device)
    return {"x": x, "edge_src": es, "edge_dst": ed, "edge_feat": ef}


def _import_ellipsoid_mpnn():
    """Import EllipsoidMPNN from BRCA_V2/src (工程根在 sys.path 下含 Code/)."""
    import sys

    here = Path(__file__).resolve()
    # .../Code/BRACS/roi_preprocess/smoke_forward_tiles.py -> project root = parents[3]
    proj_root = here.parents[3]
    src = proj_root / "Code" / "BRCA_V2" / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from elc_iso_radius_grow.model import EllipsoidMPNN  # type: ignore

    return EllipsoidMPNN


def run(
    *,
    index_parquet: Path,
    ckpt_path: Path,
    out_json: Path,
    n_samples: int,
    seed: int,
    min_nodes: int,
) -> Dict[str, Any]:
    EllipsoidMPNN = _import_ellipsoid_mpnn()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt.get("cfg") or {}
    zcfg = cfg.get("elc_iso_radius_grow", {})
    mcfg = zcfg.get("model", {})
    directions = int(zcfg.get("directions_2d", 36))
    in_dim = directions + 2

    model = EllipsoidMPNN(
        in_dim=in_dim,
        edge_dim=3,
        hidden_dim=int(mcfg.get("hidden_dim", 128)),
        layers=int(mcfg.get("layers", 3)),
        dropout=float(mcfg.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    df = pd.read_parquet(index_parquet)
    if "n_nodes" in df.columns:
        df = df[df["n_nodes"] >= int(min_nodes)].reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError("index empty after filter")

    rng = random.Random(int(seed))
    k = min(int(n_samples), len(df))
    pick = rng.sample(range(len(df)), k=k)
    rows: List[Dict[str, Any]] = []

    for i in pick:
        r = df.iloc[i]
        sp = Path(str(r["sample_path"]))
        z = np.load(sp, allow_pickle=False)
        xy = z["xy"]
        rho2d = z["rho2d"]
        if int(xy.shape[1]) != 2 or int(rho2d.shape[1]) != directions:
            raise ValueError(
                f"shape mismatch patch={r.get('patch_id')}: xy{xy.shape} rho{rho2d.shape} expect rho_dim={directions}"
            )
        batch = _merge_one_sample(
            xy, rho2d, z["edge_src"], z["edge_dst"], z["edge_feat"], z["mask_area"], device
        )
        with torch.no_grad():
            out = model(
                batch["x"],
                edge_src=batch["edge_src"],
                edge_dst=batch["edge_dst"],
                edge_feat=batch["edge_feat"],
            )
        def _stat(t: torch.Tensor) -> Dict[str, float]:
            a = t.detach().float().cpu().numpy().ravel()
            if a.size == 0:
                return {"nan": 0.0, "min": 0.0, "max": 0.0}
            return {
                "nan": float(np.isnan(a).mean()),
                "min": float(np.nanmin(a)),
                "max": float(np.nanmax(a)),
            }

        rows.append(
            {
                "patch_id": str(r.get("patch_id", "")),
                "sample_path": str(sp),
                "n_nodes": int(r.get("n_nodes", xy.shape[0])),
                "n_edges": int(r.get("n_edges", z["edge_src"].shape[0])),
                "out_dxdy": _stat(out["dxdy"]),
                "out_z_cell": _stat(out["z_cell_raw"].unsqueeze(-1)),
                "out_z_nuc": _stat(out["z_nuc_raw"].unsqueeze(-1)),
                "out_diag": _stat(out["diag_raw"]),
                "out_off": _stat(out["off"]),
            }
        )

    report: Dict[str, Any] = {
        "ok": True,
        "device": str(device),
        "ckpt_path": str(ckpt_path),
        "index_parquet": str(index_parquet),
        "n_samples_requested": int(n_samples),
        "n_samples_run": k,
        "seed": int(seed),
        "min_nodes": int(min_nodes),
        "model_in_dim": in_dim,
        "checkpoint_epoch": ckpt.get("epoch"),
        "rows": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="BRACS tiles smoke forward (elc_iso_radius_grow)")
    p.add_argument("--index-parquet", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--n-samples", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-nodes", type=int, default=2, help="跳过无边或单核 patch")
    args = p.parse_args(argv)
    run(
        index_parquet=Path(args.index_parquet),
        ckpt_path=Path(args.ckpt),
        out_json=Path(args.out_json),
        n_samples=int(args.n_samples),
        seed=int(args.seed),
        min_nodes=int(args.min_nodes),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
