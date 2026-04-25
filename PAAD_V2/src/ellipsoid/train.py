from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .io import ensure_ellipsoid_dirs, resolve_run_root
from .losses import fibonacci_sphere, losses_for_patch
from .model import EllipsoidMPNN


class EllipsoidPatchDataset(Dataset):
    def __init__(self, index_df: pd.DataFrame) -> None:
        self.index_df = index_df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.index_df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.index_df.iloc[idx]
        x = np.load(Path(str(row["sample_path"])), allow_pickle=False)
        return {
            "patch_id": str(x["patch_id"]),
            "xy": x["xy"].astype(np.float32),
            "rho2d": x["rho2d"].astype(np.float32),
            "edge_src": x["edge_src"].astype(np.int64),
            "edge_dst": x["edge_dst"].astype(np.int64),
            "edge_feat": x["edge_feat"].astype(np.float32),
            "mask_area": x["mask_area"].astype(np.float32),
        }


def merge_samples_for_batch(samples: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    xs: List[torch.Tensor] = []
    xys: List[torch.Tensor] = []
    rho2ds: List[torch.Tensor] = []
    edge_srcs: List[torch.Tensor] = []
    edge_dsts: List[torch.Tensor] = []
    edge_feats: List[torch.Tensor] = []
    mask_areas: List[torch.Tensor] = []
    node_ptr: List[int] = [0]
    edge_ptr: List[int] = [0]
    n_off = 0
    e_off = 0

    for s in samples:
        xy = torch.tensor(s["xy"], dtype=torch.float32, device=device)
        rho2d = torch.tensor(s["rho2d"], dtype=torch.float32, device=device)
        x = torch.cat([xy, rho2d], dim=1)
        es = torch.tensor(s["edge_src"], dtype=torch.long, device=device) + n_off
        ed = torch.tensor(s["edge_dst"], dtype=torch.long, device=device) + n_off
        ef = torch.tensor(s["edge_feat"], dtype=torch.float32, device=device)
        ma = torch.tensor(s["mask_area"], dtype=torch.float32, device=device)

        xs.append(x)
        xys.append(xy)
        rho2ds.append(rho2d)
        edge_srcs.append(es)
        edge_dsts.append(ed)
        edge_feats.append(ef)
        mask_areas.append(ma)

        n_off += int(x.shape[0])
        e_off += int(es.shape[0])
        node_ptr.append(n_off)
        edge_ptr.append(e_off)

    return {
        "x": torch.cat(xs, dim=0),
        "xy": torch.cat(xys, dim=0),
        "rho2d": torch.cat(rho2ds, dim=0),
        "edge_src": torch.cat(edge_srcs, dim=0) if edge_srcs else torch.zeros((0,), dtype=torch.long, device=device),
        "edge_dst": torch.cat(edge_dsts, dim=0) if edge_dsts else torch.zeros((0,), dtype=torch.long, device=device),
        "edge_feat": torch.cat(edge_feats, dim=0) if edge_feats else torch.zeros((0, 3), dtype=torch.float32, device=device),
        "mask_area": torch.cat(mask_areas, dim=0),
        "node_ptr": node_ptr,
        "edge_ptr": edge_ptr,
    }


def select_index_for_stage(dirs, stage: str) -> pd.DataFrame:
    p = dirs.data / ("index_smoke.parquet" if str(stage).lower() == "smoke" else "index.parquet")
    if not p.exists():
        raise FileNotFoundError(f"index file missing: {p}")
    return pd.read_parquet(p)


def run_train_ellipsoid(cfg: Dict[str, Any], run_id: str, stage: str, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_ellipsoid_dirs(run_root)
    stage = str(stage).lower()
    index_df = select_index_for_stage(dirs, stage)
    if index_df.empty:
        raise RuntimeError("empty training index")

    ecfg = cfg["ellipsoid"]
    mcfg = ecfg["model"]
    tcfg = ecfg["train"]

    dataset = EllipsoidPatchDataset(index_df=index_df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EllipsoidMPNN(
        in_dim=int(ecfg["directions_2d"]) + 2,
        edge_dim=3,
        hidden_dim=int(mcfg["hidden_dim"]),
        layers=int(mcfg["layers"]),
        dropout=float(mcfg["dropout"]),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))

    epochs = int(tcfg["epochs_smoke"] if stage == "smoke" else tcfg["epochs_full"])
    max_patches = int(tcfg.get("max_patches_per_epoch", 0))
    batch_size = int(max(1, tcfg.get("batch_size", 16)))

    vtest = fibonacci_sphere(int(ecfg["loss"].get("pair_test_dirs", 48))).to(device)

    hist_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()
    for ep in range(1, epochs + 1):
        ep_loss: List[float] = []
        ep_terms: Dict[str, List[float]] = {"l_contain": [], "l_margin": [], "l_pair": [], "l_smooth": [], "l_shift": []}
        order = np.random.permutation(len(dataset))
        if max_patches > 0:
            order = order[:max_patches]

        for step_start in range(0, len(order), batch_size):
            chunk = order[step_start : step_start + batch_size].tolist()
            if not chunk:
                continue
            samples = [dataset[int(idx)] for idx in chunk]
            merged = merge_samples_for_batch(samples=samples, device=device)
            out_all = model(x=merged["x"], edge_src=merged["edge_src"], edge_dst=merged["edge_dst"], edge_feat=merged["edge_feat"])

            opt.zero_grad(set_to_none=True)
            chunk_n = float(len(chunk))
            loss_total = torch.zeros((), dtype=merged["x"].dtype, device=device)

            for inner_i in range(len(chunk)):
                n0 = int(merged["node_ptr"][inner_i])
                n1 = int(merged["node_ptr"][inner_i + 1])
                e0 = int(merged["edge_ptr"][inner_i])
                e1 = int(merged["edge_ptr"][inner_i + 1])
                losses = losses_for_patch(
                    sample={
                        "xy": merged["xy"][n0:n1],
                        "rho2d": merged["rho2d"][n0:n1],
                        "edge_src": merged["edge_src"][e0:e1] - n0,
                        "edge_dst": merged["edge_dst"][e0:e1] - n0,
                        "mask_area": merged["mask_area"][n0:n1],
                    },
                    out={
                        "dxdy": out_all["dxdy"][n0:n1],
                        "z_raw": out_all["z_raw"][n0:n1],
                        "diag_raw": out_all["diag_raw"][n0:n1],
                        "off": out_all["off"][n0:n1],
                    },
                    cfg=cfg,
                    vtest=vtest,
                )
                loss_total = loss_total + (losses["loss"] / chunk_n)
                ep_loss.append(float(losses["loss"].detach().cpu().item()))
                for k in ep_terms.keys():
                    ep_terms[k].append(float(losses[k].detach().cpu().item()))
                j = step_start + inner_i
                if j <= 3 and ep == 1:
                    logger.info(
                        "train patch %d/%d ep=%d loss=%.6f batch=%d merged_nodes=%d",
                        j,
                        len(order),
                        ep,
                        ep_loss[-1],
                        len(chunk),
                        int(merged["x"].shape[0]),
                    )

            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

        row = {
            "epoch": ep,
            "loss_total": float(np.mean(ep_loss)) if ep_loss else float("nan"),
            "loss_contain": float(np.mean(ep_terms["l_contain"])) if ep_terms["l_contain"] else float("nan"),
            "loss_margin": float(np.mean(ep_terms["l_margin"])) if ep_terms["l_margin"] else float("nan"),
            "loss_pair": float(np.mean(ep_terms["l_pair"])) if ep_terms["l_pair"] else float("nan"),
            "loss_smooth": float(np.mean(ep_terms["l_smooth"])) if ep_terms["l_smooth"] else float("nan"),
            "loss_shift": float(np.mean(ep_terms["l_shift"])) if ep_terms["l_shift"] else float("nan"),
        }
        hist_rows.append(row)
        logger.info(
            "epoch %d/%d total=%.6f contain=%.6f margin=%.6f pair=%.6f smooth=%.6f shift=%.6f",
            ep,
            epochs,
            row["loss_total"],
            row["loss_contain"],
            row["loss_margin"],
            row["loss_pair"],
            row["loss_smooth"],
            row["loss_shift"],
        )

    ckpt_path = dirs.checkpoints / f"ellipsoid_{stage}_{time.strftime('%Y%m%d_%H%M%S')}.pt"
    torch.save({"model_state": model.state_dict(), "cfg": cfg, "run_id": run_id, "stage": stage}, ckpt_path)
    pd.DataFrame(hist_rows).to_csv(dirs.meta / f"train_metrics_{stage}.csv", index=False)
    summary = {
        "run_id": run_id,
        "stage": stage,
        "epochs": epochs,
        "n_patches": int(len(index_df)),
        "ckpt_path": str(ckpt_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / f"train_summary_{stage}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
