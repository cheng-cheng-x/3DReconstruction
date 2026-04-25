from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .data import run_build_elc_iso_radius_grow_data
from .io import (
    ensure_elc_iso_radius_grow_dirs,
    has_data_cache,
    resolve_elc_iso_radius_grow_workspace,
    resolve_run_root,
)
from .losses import losses_for_merged
from .model import EllipsoidMPNN


def set_training_seed(seed: int, *, cudnn_deterministic: bool = False) -> None:
    """Fix Python / NumPy / Torch RNGs for repeatable runs (best-effort on CUDA)."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2**32 - 1))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    if cudnn_deterministic and torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _env_truthy(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return v in ("1", "true", "yes", "on")


class EllipsoidLayerContinuationPatchDataset(Dataset):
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
    n_off = 0
    e_off = 0
    node_ptr: List[int] = [0]
    edge_ptr: List[int] = [0]

    for bi, s in enumerate(samples):
        if torch.is_tensor(s["xy"]):
            xy = s["xy"].to(dtype=torch.float32)
        else:
            xy = torch.tensor(s["xy"], dtype=torch.float32)
        if torch.is_tensor(s["rho2d"]):
            rho2d = s["rho2d"].to(dtype=torch.float32)
        else:
            rho2d = torch.tensor(s["rho2d"], dtype=torch.float32)
        x = torch.cat([xy, rho2d], dim=1)
        if torch.is_tensor(s["edge_src"]):
            es = s["edge_src"].to(dtype=torch.long) + n_off
        else:
            es = torch.tensor(s["edge_src"], dtype=torch.long) + n_off
        if torch.is_tensor(s["edge_dst"]):
            ed = s["edge_dst"].to(dtype=torch.long) + n_off
        else:
            ed = torch.tensor(s["edge_dst"], dtype=torch.long) + n_off
        if torch.is_tensor(s["edge_feat"]):
            ef = s["edge_feat"].to(dtype=torch.float32)
        else:
            ef = torch.tensor(s["edge_feat"], dtype=torch.float32)
        if torch.is_tensor(s["mask_area"]):
            ma = s["mask_area"].to(dtype=torch.float32)
        else:
            ma = torch.tensor(s["mask_area"], dtype=torch.float32)

        xs.append(x)
        xys.append(xy)
        rho2ds.append(rho2d)
        edge_srcs.append(es)
        edge_dsts.append(ed)
        edge_feats.append(ef)
        mask_areas.append(ma)
        node_batches.append(torch.full((int(x.shape[0]),), int(bi), dtype=torch.long))

        n_off += int(x.shape[0])
        e_off += int(es.shape[0])
        node_ptr.append(n_off)
        edge_ptr.append(e_off)

    x_cpu = torch.cat(xs, dim=0)
    xy_cpu = torch.cat(xys, dim=0)
    rho2d_cpu = torch.cat(rho2ds, dim=0)
    edge_src_cpu = torch.cat(edge_srcs, dim=0) if edge_srcs else torch.zeros((0,), dtype=torch.long)
    edge_dst_cpu = torch.cat(edge_dsts, dim=0) if edge_dsts else torch.zeros((0,), dtype=torch.long)
    edge_feat_cpu = torch.cat(edge_feats, dim=0) if edge_feats else torch.zeros((0, 3), dtype=torch.float32)
    mask_area_cpu = torch.cat(mask_areas, dim=0)
    node_batch_cpu = torch.cat(node_batches, dim=0) if node_batches else torch.zeros((0,), dtype=torch.long)

    return {
        "x": x_cpu.to(device=device, non_blocking=True),
        "xy": xy_cpu.to(device=device, non_blocking=True),
        "rho2d": rho2d_cpu.to(device=device, non_blocking=True),
        "edge_src": edge_src_cpu.to(device=device, non_blocking=True),
        "edge_dst": edge_dst_cpu.to(device=device, non_blocking=True),
        "edge_feat": edge_feat_cpu.to(device=device, non_blocking=True),
        "mask_area": mask_area_cpu.to(device=device, non_blocking=True),
        "node_batch": node_batch_cpu.to(device=device, non_blocking=True),
        "n_batch": int(len(samples)),
        "node_ptr": node_ptr,
        "edge_ptr": edge_ptr,
    }


def collate_patch_samples(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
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
    dataset: EllipsoidLayerContinuationPatchDataset,
    batch_size: int,
    max_patches: int,
    device: torch.device,
    cfg: Dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
    persistent_workers: bool = False,
    logger: Any = None,
    data_seed: int | None = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(mode=is_train)

    ep_weight = 0.0
    stats_dtype = torch.float64
    ep_loss_sum = torch.zeros((), dtype=stats_dtype, device=device)
    ep_terms_sum: Dict[str, torch.Tensor] = {
        "l_contain3d": torch.zeros((), dtype=stats_dtype, device=device),
        "l_ncr": torch.zeros((), dtype=stats_dtype, device=device),
        "l_iso": torch.zeros((), dtype=stats_dtype, device=device),
        "l_grow": torch.zeros((), dtype=stats_dtype, device=device),
        "l_sep": torch.zeros((), dtype=stats_dtype, device=device),
        "l_shift": torch.zeros((), dtype=stats_dtype, device=device),
        "l_zrange": torch.zeros((), dtype=stats_dtype, device=device),
        "l_zspread": torch.zeros((), dtype=stats_dtype, device=device),
        "l_layer": torch.zeros((), dtype=stats_dtype, device=device),
    }

    if len(dataset) == 0:
        return {
            "loss_total": float("nan"),
            "loss_contain3d": float("nan"),
            "loss_ncr": float("nan"),
            "loss_iso": float("nan"),
            "loss_grow": float("nan"),
            "loss_sep": float("nan"),
            "loss_shift": float("nan"),
            "loss_zrange": float("nan"),
            "loss_zspread": float("nan"),
            "loss_layer": float("nan"),
        }

    if is_train and max_patches > 0 and max_patches < len(dataset):
        if data_seed is not None:
            perm_rng = np.random.default_rng(int(data_seed) & 0xFFFFFFFF)
            order = perm_rng.permutation(len(dataset))[:max_patches].tolist()
        else:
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
    if data_seed is not None and is_train:
        g = torch.Generator()
        g.manual_seed(int(data_seed) & 0xFFFFFFFFFFFFFFFF)
        loader_kwargs["generator"] = g
    nw = int(max(0, num_workers))
    if nw > 0 and data_seed is not None:

        def _worker_init_fn(worker_id: int) -> None:
            ws = (int(data_seed) + int(worker_id) * 97) & 0xFFFFFFFF
            random.seed(ws)
            np.random.seed(ws)

        loader_kwargs["worker_init_fn"] = _worker_init_fn

    if nw > 0:
        loader_kwargs["persistent_workers"] = bool(persistent_workers)
        loader_kwargs["prefetch_factor"] = int(max(2, prefetch_factor))

    loader = DataLoader(**loader_kwargs)
    profile = _env_truthy("ELC_PROFILE_TIMINGS")
    try:
        log_every = max(1, int(os.environ.get("ELC_PROFILE_LOG_EVERY", "20")))
    except ValueError:
        log_every = 20
    sum_wait = 0.0
    sum_merge = 0.0
    sum_compute = 0.0
    n_timing_batches = 0
    t_mark = time.perf_counter()
    for samples in loader:
        t_wait = time.perf_counter() - t_mark
        if not samples:
            t_mark = time.perf_counter()
            continue
        t_merge0 = time.perf_counter()
        merged = merge_samples_for_batch(samples=samples, device=device)
        t_merge1 = time.perf_counter()
        t_merge = t_merge1 - t_merge0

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
            )
            loss_total = losses["loss"]

            if is_train:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        t_compute = time.perf_counter() - t_merge1

        if profile and logger is not None:
            sum_wait += t_wait
            sum_merge += t_merge
            sum_compute += t_compute
            n_timing_batches += 1
            if n_timing_batches % log_every == 0:
                logger.info(
                    "elc_timing batch=%d wait_s=%.4f merge_h2d_s=%.4f compute_s=%.4f n_graphs=%d n_nodes=%d",
                    n_timing_batches,
                    t_wait,
                    t_merge,
                    t_compute,
                    int(len(samples)),
                    int(merged["x"].shape[0]),
                )

        w = float(len(samples))
        ep_weight += w
        ep_loss_sum = ep_loss_sum + losses["loss"].detach().to(dtype=stats_dtype) * w
        for k in ep_terms_sum.keys():
            ep_terms_sum[k] = ep_terms_sum[k] + losses[k].detach().to(dtype=stats_dtype) * w
        t_mark = time.perf_counter()

    if profile and logger is not None and n_timing_batches > 0:
        nb = float(n_timing_batches)
        logger.info(
            "elc_timing epoch_mean batches=%d wait_s=%.4f merge_h2d_s=%.4f compute_s=%.4f train=%s",
            n_timing_batches,
            sum_wait / nb,
            sum_merge / nb,
            sum_compute / nb,
            str(is_train),
        )

    ep_loss_sum_v = float(ep_loss_sum.cpu().item()) if ep_weight > 0 else float("nan")
    ep_terms_sum_v: Dict[str, float] = {}
    for k, v in ep_terms_sum.items():
        ep_terms_sum_v[k] = float(v.cpu().item()) if ep_weight > 0 else float("nan")
    return {
        "loss_total": (ep_loss_sum_v / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_contain3d": (ep_terms_sum_v["l_contain3d"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_ncr": (ep_terms_sum_v["l_ncr"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_iso": (ep_terms_sum_v["l_iso"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_grow": (ep_terms_sum_v["l_grow"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_sep": (ep_terms_sum_v["l_sep"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_shift": (ep_terms_sum_v["l_shift"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_zrange": (ep_terms_sum_v["l_zrange"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_zspread": (ep_terms_sum_v["l_zspread"] / ep_weight) if ep_weight > 0 else float("nan"),
        "loss_layer": (ep_terms_sum_v["l_layer"] / ep_weight) if ep_weight > 0 else float("nan"),
    }


def _evaluate_on_test(
    *,
    model: EllipsoidMPNN,
    test_ds: EllipsoidLayerContinuationPatchDataset,
    batch_size: int,
    device: torch.device,
    cfg: Dict[str, Any],
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
    persistent_workers: bool = False,
    logger: Any = None,
    data_seed: int | None = None,
) -> Dict[str, float]:
    with torch.no_grad():
        return _run_epoch(
            model=model,
            dataset=test_ds,
            batch_size=batch_size,
            max_patches=0,
            device=device,
            cfg=cfg,
            optimizer=None,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            logger=logger,
            data_seed=data_seed,
        )


def run_train_elc_iso_radius_grow(
    cfg: Dict[str, Any],
    run_id: str,
    stage: str,
    logger,
    *,
    warm_start_ckpt: str | None = None,
) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    workspace = resolve_elc_iso_radius_grow_workspace(cfg, run_id)
    dirs = ensure_elc_iso_radius_grow_dirs(workspace)
    stage = str(stage).lower()

    if has_data_cache(dirs.data):
        logger.info("elc-iso-radius-grow data cache hit: %s", str(dirs.data))
    else:
        logger.info("elc-iso-radius-grow data cache miss, building data first")
        build_out = run_build_elc_iso_radius_grow_data(cfg=cfg, run_id=run_id, logger=logger)
        logger.info(
            "build completed before training: success=%s failed=%s source=%s",
            build_out.get("n_success"),
            build_out.get("n_failed"),
            build_out.get("source"),
        )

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

    zcfg = cfg["elc_iso_radius_grow"]
    mcfg = zcfg["model"]
    tcfg = zcfg["train"]
    es_cfg = zcfg.get("early_stopping", {})
    sch_cfg = zcfg.get("scheduler", {})

    train_ds = EllipsoidLayerContinuationPatchDataset(index_df=train_df)
    val_ds = EllipsoidLayerContinuationPatchDataset(index_df=val_df)
    test_ds = EllipsoidLayerContinuationPatchDataset(index_df=test_df)

    base_seed = int(cfg.get("seed", 42))
    repro = bool(tcfg.get("reproducible", True))
    cudnn_det = bool(tcfg.get("cudnn_deterministic", True))
    if repro:
        set_training_seed(base_seed, cudnn_deterministic=cudnn_det)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EllipsoidMPNN(
        in_dim=int(zcfg["directions_2d"]) + 2,
        edge_dim=3,
        hidden_dim=int(mcfg["hidden_dim"]),
        layers=int(mcfg["layers"]),
        dropout=float(mcfg["dropout"]),
    ).to(device)

    ws = (warm_start_ckpt or os.environ.get("ELC_IRG_WARM_START_CKPT", "") or "").strip() or None
    if ws:
        ckpt_path = Path(ws).expanduser()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"warm-start checkpoint not found: {ckpt_path}")
        state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"], strict=True)
        logger.info(
            "warm-start: loaded model_state from %s (saved epoch=%s)",
            ckpt_path,
            state.get("epoch"),
        )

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
    persistent_workers = bool(tcfg.get("persistent_workers", False))
    eval_num_workers = int(max(0, tcfg.get("eval_num_workers", 0)))
    eval_pin_memory = bool(device.type == "cuda" and bool(tcfg.get("eval_pin_memory", False)))
    eval_persistent_workers = bool(tcfg.get("eval_persistent_workers", persistent_workers))

    if num_workers > 0 or eval_num_workers > 0:
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except RuntimeError:
            pass

    best_ckpt = dirs.checkpoints / "elc_iso_radius_grow_best.pt"
    last_ckpt = dirs.checkpoints / "elc_iso_radius_grow_last.pt"

    es_patience = int(es_cfg.get("patience", 8))
    es_min_delta = float(es_cfg.get("min_delta", 1e-4))

    best_val = float("inf")
    best_epoch = 0
    best_wait = 0
    stopped_early = False

    hist_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        epoch_data_seed = (base_seed + ep * 1_000_003) & 0x7FFFFFFF if repro else None
        train_stats = _run_epoch(
            model=model,
            dataset=train_ds,
            batch_size=batch_size,
            max_patches=max_patches,
            device=device,
            cfg=cfg,
            optimizer=opt,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            logger=logger,
            data_seed=epoch_data_seed,
        )

        with torch.no_grad():
            val_stats = _run_epoch(
                model=model,
                dataset=val_ds,
                batch_size=batch_size,
                max_patches=0,
                device=device,
                cfg=cfg,
                optimizer=None,
                num_workers=eval_num_workers,
                pin_memory=eval_pin_memory,
                prefetch_factor=prefetch_factor,
                persistent_workers=eval_persistent_workers,
                logger=logger,
                data_seed=(epoch_data_seed + 10_000_000) & 0x7FFFFFFF if repro else None,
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
            "train_loss_iso": train_stats["loss_iso"],
            "train_loss_grow": train_stats["loss_grow"],
            "train_loss_sep": train_stats["loss_sep"],
            "train_loss_shift": train_stats["loss_shift"],
            "train_loss_zrange": train_stats["loss_zrange"],
            "train_loss_zspread": train_stats["loss_zspread"],
            "train_loss_layer": train_stats["loss_layer"],
            "val_loss_total": val_stats["loss_total"],
            "val_loss_contain3d": val_stats["loss_contain3d"],
            "val_loss_ncr": val_stats["loss_ncr"],
            "val_loss_iso": val_stats["loss_iso"],
            "val_loss_grow": val_stats["loss_grow"],
            "val_loss_sep": val_stats["loss_sep"],
            "val_loss_shift": val_stats["loss_shift"],
            "val_loss_zrange": val_stats["loss_zrange"],
            "val_loss_zspread": val_stats["loss_zspread"],
            "val_loss_layer": val_stats["loss_layer"],
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "early_stop_wait": best_wait,
        }
        hist_rows.append(row)

        logger.info(
            "epoch %d/%d lr=%.6g train=%.6f val=%.6f train_iso=%.6f val_iso=%.6f train_grow=%.6f val_grow=%.6f train_zrange=%.6f val_zrange=%.6f train_zspread=%.6f val_zspread=%.6f train_layer=%.6f val_layer=%.6f best=%.6f wait=%d",
            ep,
            epochs,
            lr_now,
            row["train_loss_total"],
            row["val_loss_total"],
            row["train_loss_iso"],
            row["val_loss_iso"],
            row["train_loss_grow"],
            row["val_loss_grow"],
            row["train_loss_zrange"],
            row["val_loss_zrange"],
            row["train_loss_zspread"],
            row["val_loss_zspread"],
            row["train_loss_layer"],
            row["val_loss_layer"],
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
        num_workers=eval_num_workers,
        pin_memory=eval_pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=eval_persistent_workers,
        logger=logger,
        data_seed=(base_seed + 99_000_000) & 0x7FFFFFFF if repro else None,
    )

    metrics_path = dirs.meta / f"train_metrics_{stage}.csv"
    pd.DataFrame(hist_rows).to_csv(metrics_path, index=False)

    test_metrics = {
        "stage": stage,
        "checkpoint": str(best_ckpt),
        "loss_total": test_stats["loss_total"],
        "loss_contain3d": test_stats["loss_contain3d"],
        "loss_ncr": test_stats["loss_ncr"],
        "loss_iso": test_stats["loss_iso"],
        "loss_grow": test_stats["loss_grow"],
        "loss_sep": test_stats["loss_sep"],
        "loss_shift": test_stats["loss_shift"],
        "loss_zrange": test_stats["loss_zrange"],
        "loss_zspread": test_stats["loss_zspread"],
        "loss_layer": test_stats["loss_layer"],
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
