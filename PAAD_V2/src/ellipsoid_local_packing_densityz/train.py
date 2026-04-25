from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .io import ensure_ellipsoid_local_packing_densityz_dirs, resolve_run_root
from .losses import fibonacci_sphere, losses_for_merged
from .model import EllipsoidMPNN


class EllipsoidLocalPackingDensityZPatchDataset(Dataset):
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
    node_batches: List[torch.Tensor] = []
    node_ptr: List[int] = [0]
    edge_ptr: List[int] = [0]
    n_off = 0
    e_off = 0

    for bi, s in enumerate(samples):
        if torch.is_tensor(s["xy"]):
            xy = s["xy"].to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            xy = torch.tensor(s["xy"], dtype=torch.float32, device=device)
        if torch.is_tensor(s["rho2d"]):
            rho2d = s["rho2d"].to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            rho2d = torch.tensor(s["rho2d"], dtype=torch.float32, device=device)
        x = torch.cat([xy, rho2d], dim=1)
        if torch.is_tensor(s["edge_src"]):
            es = s["edge_src"].to(device=device, dtype=torch.long, non_blocking=True) + n_off
        else:
            es = torch.tensor(s["edge_src"], dtype=torch.long, device=device) + n_off
        if torch.is_tensor(s["edge_dst"]):
            ed = s["edge_dst"].to(device=device, dtype=torch.long, non_blocking=True) + n_off
        else:
            ed = torch.tensor(s["edge_dst"], dtype=torch.long, device=device) + n_off
        if torch.is_tensor(s["edge_feat"]):
            ef = s["edge_feat"].to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            ef = torch.tensor(s["edge_feat"], dtype=torch.float32, device=device)
        if torch.is_tensor(s["mask_area"]):
            ma = s["mask_area"].to(device=device, dtype=torch.float32, non_blocking=True)
        else:
            ma = torch.tensor(s["mask_area"], dtype=torch.float32, device=device)

        xs.append(x)
        xys.append(xy)
        rho2ds.append(rho2d)
        edge_srcs.append(es)
        edge_dsts.append(ed)
        edge_feats.append(ef)
        mask_areas.append(ma)
        node_batches.append(torch.full((int(x.shape[0]),), int(bi), dtype=torch.long, device=device))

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
        "node_batch": torch.cat(node_batches, dim=0) if node_batches else torch.zeros((0,), dtype=torch.long, device=device),
        "n_batch": int(len(samples)),
        "node_ptr": node_ptr,
        "edge_ptr": edge_ptr,
    }


def collate_patch_samples(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Convert ndarray -> CPU tensors in workers. Then pin_memory can pin recursively.
    out: List[Dict[str, Any]] = []
    for s in samples:
        out.append(
            {
                "patch_id": s["patch_id"],
                "xy": torch.from_numpy(s["xy"]),
                "rho2d": torch.from_numpy(s["rho2d"]),
                "edge_src": torch.from_numpy(s["edge_src"]),
                "edge_dst": torch.from_numpy(s["edge_dst"]),
                "edge_feat": torch.from_numpy(s["edge_feat"]),
                "mask_area": torch.from_numpy(s["mask_area"]),
            }
        )
    return out


def _read_index(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"index file missing: {path}")
    return pd.read_parquet(path)


def select_split_indices(dirs, stage: str) -> Dict[str, pd.DataFrame]:
    stage = str(stage).lower()
    train_all = _read_index(dirs.data / "index_train.parquet")
    val_df = _read_index(dirs.data / "index_val.parquet")
    test_df = _read_index(dirs.data / "index_test.parquet")

    if stage == "smoke":
        smoke_path = dirs.data / "index_smoke.parquet"
        train_df = _read_index(smoke_path if smoke_path.exists() else (dirs.data / "index_train.parquet"))
    else:
        train_df = train_all

    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def _run_epoch(
    *,
    model: EllipsoidMPNN,
    dataset: EllipsoidLocalPackingDensityZPatchDataset,
    batch_size: int,
    max_patches: int,
    device: torch.device,
    cfg: Dict[str, Any],
    vtest: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(mode=is_train)

    ep_weight = 0.0
    ep_loss_sum = 0.0
    ep_terms_sum: Dict[str, float] = {
        "l_contain3d": 0.0,
        "l_ncr": 0.0,
        "l_axis": 0.0,
        "l_sep": 0.0,
        "l_contact_soft": 0.0,
        "l_shift": 0.0,
        "l_zrange": 0.0,
        "l_zspread": 0.0,
        "l_densityz": 0.0,
    }

    if len(dataset) == 0:
        return {
            "loss_total": float("nan"),
            "loss_contain3d": float("nan"),
            "loss_ncr": float("nan"),
            "loss_axis": float("nan"),
            "loss_sep": float("nan"),
            "loss_contact": float("nan"),
            "loss_shift": float("nan"),
            "loss_zrange": float("nan"),
            "loss_zspread": float("nan"),
            "loss_densityz": float("nan"),
        }

    if is_train and max_patches > 0 and max_patches < len(dataset):
        order = np.random.permutation(len(dataset))[:max_patches].tolist()
        work_ds = Subset(dataset, order)
    else:
        work_ds = dataset

    loader_kwargs: Dict[str, Any] = {
        "dataset": work_ds,
        "batch_size": int(max(1, batch_size)),
        "shuffle": bool(is_train),
        "num_workers": int(max(0, num_workers)),
        "pin_memory": bool(pin_memory),
        "collate_fn": collate_patch_samples,
        "drop_last": False,
    }
    if int(max(0, num_workers)) > 0:
        # _run_epoch creates a fresh DataLoader every call (train/val/test),
        # so enabling persistent_workers can leak worker resources across epochs.
        loader_kwargs["persistent_workers"] = False
        loader_kwargs["prefetch_factor"] = int(max(2, prefetch_factor))

    loader = DataLoader(**loader_kwargs)

    for samples in loader:
        if not samples:
            continue
        merged = merge_samples_for_batch(samples=samples, device=device)

        if is_train:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            out_all = model(
                x=merged["x"],
                edge_src=merged["edge_src"],
                edge_dst=merged["edge_dst"],
                edge_feat=merged["edge_feat"],
            )

            losses = losses_for_merged(
                sample={
                    "xy": merged["xy"],
                    "rho2d": merged["rho2d"],
                    "edge_src": merged["edge_src"],
                    "edge_dst": merged["edge_dst"],
                    "mask_area": merged["mask_area"],
                    "node_batch": merged["node_batch"],
                    "n_batch": merged["n_batch"],
                },
                out={
                    "dxdy": out_all["dxdy"],
                    "z_cell_raw": out_all["z_cell_raw"],
                    "z_nuc_raw": out_all["z_nuc_raw"],
                    "diag_raw": out_all["diag_raw"],
                    "off": out_all["off"],
                },
                cfg=cfg,
                vtest=vtest,
            )
            loss_total = losses["loss"]

            if is_train:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        w = float(len(samples))
        ep_weight += w
        ep_loss_sum += float(losses["loss"].detach().cpu().item()) * w
        for k in ep_terms_sum.keys():
            ep_terms_sum[k] += float(losses[k].detach().cpu().item()) * w

    return {
        "loss_total": (ep_loss_sum / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_contain3d": (ep_terms_sum["l_contain3d"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_ncr": (ep_terms_sum["l_ncr"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_axis": (ep_terms_sum["l_axis"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_sep": (ep_terms_sum["l_sep"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_contact": (ep_terms_sum["l_contact_soft"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_shift": (ep_terms_sum["l_shift"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_zrange": (ep_terms_sum["l_zrange"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_zspread": (ep_terms_sum["l_zspread"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_densityz": (ep_terms_sum["l_densityz"] / ep_weight) if ep_weight > 0 else float("nan"),
    }


def _evaluate_on_test(
    *,
    model: EllipsoidMPNN,
    test_ds: EllipsoidLocalPackingDensityZPatchDataset,
    batch_size: int,
    device: torch.device,
    cfg: Dict[str, Any],
    vtest: torch.Tensor,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
) -> Dict[str, float]:
    with torch.no_grad():
        return _run_epoch(
            model=model,
            dataset=test_ds,
            batch_size=batch_size,
            max_patches=0,
            device=device,
            cfg=cfg,
            vtest=vtest,
            optimizer=None,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
        )


def run_train_ellipsoid_local_packing_densityz(cfg: Dict[str, Any], run_id: str, stage: str, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_ellipsoid_local_packing_densityz_dirs(run_root)
    stage = str(stage).lower()

    split_df = select_split_indices(dirs, stage)
    train_df = split_df["train"]
    val_df = split_df["val"]
    test_df = split_df["test"]

    if train_df.empty:
        raise RuntimeError("empty train split")
    if val_df.empty:
        raise RuntimeError("empty val split")
    if test_df.empty:
        raise RuntimeError("empty test split")

    zcfg = cfg["ellipsoid_local_packing_densityz"]
    mcfg = zcfg["model"]
    tcfg = zcfg["train"]
    es_cfg = zcfg.get("early_stopping", {})
    sch_cfg = zcfg.get("scheduler", {})

    train_ds = EllipsoidLocalPackingDensityZPatchDataset(index_df=train_df)
    val_ds = EllipsoidLocalPackingDensityZPatchDataset(index_df=val_df)
    test_ds = EllipsoidLocalPackingDensityZPatchDataset(index_df=test_df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EllipsoidMPNN(
        in_dim=int(zcfg["directions_2d"]) + 2,
        edge_dim=3,
        hidden_dim=int(mcfg["hidden_dim"]),
        layers=int(mcfg["layers"]),
        dropout=float(mcfg["dropout"]),
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=float(sch_cfg.get("factor", 0.5)),
        patience=int(sch_cfg.get("patience", 3)),
        threshold=float(sch_cfg.get("threshold", 1e-4)),
        min_lr=float(sch_cfg.get("min_lr", 1e-6)),
    )

    epochs = int(tcfg["epochs_smoke"] if stage == "smoke" else tcfg["epochs_full"])
    max_patches = int(tcfg.get("max_patches_per_epoch", 0))
    batch_size = int(max(1, tcfg.get("batch_size", 16)))
    num_workers = int(max(0, tcfg.get("num_workers", 0)))
    pin_memory = bool(device.type == "cuda" and bool(tcfg.get("pin_memory", True)))
    prefetch_factor = int(max(2, tcfg.get("prefetch_factor", 2)))
    eval_num_workers = int(max(0, tcfg.get("eval_num_workers", 0)))
    eval_pin_memory = bool(device.type == "cuda" and bool(tcfg.get("eval_pin_memory", False)))

    pair_dirs = int(zcfg.get("pair", {}).get("test_dirs", zcfg["loss"].get("pair_test_dirs", 48)))
    vtest = fibonacci_sphere(pair_dirs).to(device)

    best_ckpt = dirs.checkpoints / "ellipsoid_local_packing_densityz_best.pt"
    last_ckpt = dirs.checkpoints / "ellipsoid_local_packing_densityz_last.pt"

    es_patience = int(es_cfg.get("patience", 8))
    es_min_delta = float(es_cfg.get("min_delta", 1e-4))

    best_val = float("inf")
    best_epoch = 0
    best_wait = 0
    stopped_early = False

    hist_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        train_stats = _run_epoch(
            model=model,
            dataset=train_ds,
            batch_size=batch_size,
            max_patches=max_patches,
            device=device,
            cfg=cfg,
            vtest=vtest,
            optimizer=opt,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
        )

        with torch.no_grad():
            val_stats = _run_epoch(
                model=model,
                dataset=val_ds,
                batch_size=batch_size,
                max_patches=0,
                device=device,
                cfg=cfg,
                vtest=vtest,
                optimizer=None,
                num_workers=eval_num_workers,
                pin_memory=eval_pin_memory,
                prefetch_factor=prefetch_factor,
            )

        val_loss = float(val_stats["loss_total"])
        scheduler.step(val_loss)
        lr_now = float(opt.param_groups[0]["lr"])

        improved = val_loss < (best_val - es_min_delta)
        if improved:
            best_val = val_loss
            best_epoch = ep
            best_wait = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "cfg": cfg,
                    "run_id": run_id,
                    "stage": stage,
                    "epoch": ep,
                    "val_loss": best_val,
                },
                best_ckpt,
            )
        else:
            best_wait += 1

        row = {
            "epoch": ep,
            "lr": lr_now,
            "train_loss_total": train_stats["loss_total"],
            "train_loss_contain3d": train_stats["loss_contain3d"],
            "train_loss_ncr": train_stats["loss_ncr"],
            "train_loss_axis": train_stats["loss_axis"],
            "train_loss_sep": train_stats["loss_sep"],
            "train_loss_contact": train_stats["loss_contact"],
            "train_loss_shift": train_stats["loss_shift"],
            "train_loss_zrange": train_stats["loss_zrange"],
            "train_loss_zspread": train_stats["loss_zspread"],
            "train_loss_densityz": train_stats["loss_densityz"],
            "val_loss_total": val_stats["loss_total"],
            "val_loss_contain3d": val_stats["loss_contain3d"],
            "val_loss_ncr": val_stats["loss_ncr"],
            "val_loss_axis": val_stats["loss_axis"],
            "val_loss_sep": val_stats["loss_sep"],
            "val_loss_contact": val_stats["loss_contact"],
            "val_loss_shift": val_stats["loss_shift"],
            "val_loss_zrange": val_stats["loss_zrange"],
            "val_loss_zspread": val_stats["loss_zspread"],
            "val_loss_densityz": val_stats["loss_densityz"],
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "early_stop_wait": best_wait,
        }
        hist_rows.append(row)

        logger.info(
            "epoch %d/%d lr=%.6g train=%.6f val=%.6f train_zrange=%.6f val_zrange=%.6f train_zspread=%.6f val_zspread=%.6f train_densityz=%.6f val_densityz=%.6f best=%.6f wait=%d",
            ep,
            epochs,
            lr_now,
            row["train_loss_total"],
            row["val_loss_total"],
            row["train_loss_zrange"],
            row["val_loss_zrange"],
            row["train_loss_zspread"],
            row["val_loss_zspread"],
            row["train_loss_densityz"],
            row["val_loss_densityz"],
            best_val,
            best_wait,
        )

        if best_wait >= es_patience:
            stopped_early = True
            logger.info("early stopping triggered at epoch=%d (patience=%d)", ep, es_patience)
            break

    torch.save(
        {
            "model_state": model.state_dict(),
            "cfg": cfg,
            "run_id": run_id,
            "stage": stage,
            "epoch": int(hist_rows[-1]["epoch"]) if hist_rows else 0,
            "val_loss": float(hist_rows[-1]["val_loss_total"]) if hist_rows else float("nan"),
        },
        last_ckpt,
    )

    best_state = torch.load(str(best_ckpt), map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state"], strict=True)
    test_stats = _evaluate_on_test(
        model=model,
        test_ds=test_ds,
        batch_size=batch_size,
        device=device,
        cfg=cfg,
        vtest=vtest,
        num_workers=eval_num_workers,
        pin_memory=eval_pin_memory,
        prefetch_factor=prefetch_factor,
    )

    metrics_path = dirs.meta / f"train_metrics_{stage}.csv"
    pd.DataFrame(hist_rows).to_csv(metrics_path, index=False)

    test_metrics = {
        "stage": stage,
        "checkpoint": str(best_ckpt),
        "loss_total": test_stats["loss_total"],
        "loss_contain3d": test_stats["loss_contain3d"],
        "loss_ncr": test_stats["loss_ncr"],
        "loss_axis": test_stats["loss_axis"],
        "loss_sep": test_stats["loss_sep"],
        "loss_contact": test_stats["loss_contact"],
        "loss_shift": test_stats["loss_shift"],
        "loss_zrange": test_stats["loss_zrange"],
        "loss_zspread": test_stats["loss_zspread"],
        "loss_densityz": test_stats["loss_densityz"],
    }
    test_metrics_path = dirs.meta / f"test_metrics_{stage}.json"
    test_metrics_path.write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "run_id": run_id,
        "stage": stage,
        "epochs_requested": epochs,
        "epochs_ran": int(hist_rows[-1]["epoch"]) if hist_rows else 0,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "stopped_early": bool(stopped_early),
        "best_ckpt_path": str(best_ckpt),
        "last_ckpt_path": str(last_ckpt),
        "ckpt_path": str(best_ckpt),
        "train_metrics_path": str(metrics_path),
        "test_metrics_path": str(test_metrics_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / f"train_summary_{stage}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary
