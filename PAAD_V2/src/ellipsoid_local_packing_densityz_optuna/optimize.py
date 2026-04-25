from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import optuna
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..ellipsoid_local_packing_densityz.losses import (
    _nucleus_surface_points,
    build_L,
    build_Q,
    fibonacci_sphere,
    get_z_upper_bound,
    unique_pairs,
)
from ..ellipsoid_local_packing_densityz.model import EllipsoidMPNN
from ..ellipsoid_local_packing_densityz.train import (
    EllipsoidLocalPackingDensityZPatchDataset,
    _run_epoch,
    collate_patch_samples,
    merge_samples_for_batch,
    select_split_indices,
)
from .io import ensure_ellipsoid_local_packing_densityz_optuna_dirs, resolve_run_root


def _safe_mean(xs: List[float], default: float = 0.0) -> float:
    return float(np.mean(xs)) if xs else float(default)


def _safe_quantile(xs: List[float], q: float, default: float = 0.0) -> float:
    return float(np.quantile(xs, q)) if xs else float(default)


def _trial_cfg(base_cfg: Dict[str, Any], trial: optuna.Trial) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    ocfg = cfg["ellipsoid_local_packing_densityz_optuna"]
    zcfg = cfg["ellipsoid_local_packing_densityz"]
    lcfg = zcfg["loss"]
    scfg = ocfg.get("search", {})

    def _suggest_lambda(name: str) -> float:
        lmin_key = f"{name}_min"
        lmax_key = f"{name}_max"
        llog_key = f"{name}_log"
        if lmin_key in scfg and lmax_key in scfg:
            return float(
                trial.suggest_float(
                    name,
                    float(scfg[lmin_key]),
                    float(scfg[lmax_key]),
                    log=bool(scfg.get(llog_key, True)),
                )
            )
        return float(lcfg.get(name, 0.0))

    # Search lambda_* in total loss; J metric is fixed to contain3d + sep + axis.
    for name in [
        "lambda_contain3d",
        "lambda_ncr",
        "lambda_axis",
        "lambda_sep",
        "lambda_contact",
        "lambda_shift",
        "lambda_zrange",
        "lambda_zspread",
        "lambda_densityz",
    ]:
        lcfg[name] = _suggest_lambda(name)
    return cfg


def _eval_diagnostics(
    *,
    model: EllipsoidMPNN,
    dataset: EllipsoidLocalPackingDensityZPatchDataset,
    cfg: Dict[str, Any],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
    vtest: torch.Tensor,
) -> Dict[str, float]:
    zcfg = cfg["ellipsoid_local_packing_densityz"]
    mcfg = zcfg["model"]
    pcfg = zcfg.get("packing", {})
    contain_cfg = zcfg.get("contain3d", {})
    z_max = get_z_upper_bound(zcfg)
    z_min = float(zcfg.get("z_range", {}).get("z_min", 0.0))
    flat_q_thr = float(cfg["ellipsoid_local_packing_densityz_optuna"]["diagnostics"].get("flat_q_threshold", 0.12))

    out_rate: List[float] = []
    out_mag: List[float] = []
    q_all: List[float] = []
    aspect_all: List[float] = []
    zratio_all: List[float] = []
    sep_violation: List[float] = []
    sep_violation_mag: List[float] = []
    contact_gap: List[float] = []
    patch_has_sep: List[float] = []
    patch_has_contact: List[float] = []
    patch_zvar: List[float] = []
    patch_zspan: List[float] = []
    zrange_violation_flag: List[float] = []
    zrange_violation_mag: List[float] = []

    loader_kwargs: Dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(max(1, batch_size)),
        "shuffle": False,
        "num_workers": int(max(0, num_workers)),
        "pin_memory": bool(pin_memory),
        "collate_fn": collate_patch_samples,
        "drop_last": False,
    }
    if int(max(0, num_workers)) > 0:
        loader_kwargs["persistent_workers"] = False
        loader_kwargs["prefetch_factor"] = int(max(2, prefetch_factor))
    loader = DataLoader(**loader_kwargs)

    model.eval()
    with torch.no_grad():
        for samples in loader:
            if not samples:
                continue
            merged = merge_samples_for_batch(samples=samples, device=device)
            out = model(
                x=merged["x"],
                edge_src=merged["edge_src"],
                edge_dst=merged["edge_dst"],
                edge_feat=merged["edge_feat"],
            )

            xy = merged["xy"]
            rho2d = merged["rho2d"]
            edge_src = merged["edge_src"]
            edge_dst = merged["edge_dst"]
            node_batch = merged["node_batch"]
            n_batch = int(merged["n_batch"])

            shift = out["dxdy"]
            z_cell = float(z_max) * torch.sigmoid(out["z_cell_raw"])
            z_nuc = out["z_nuc_raw"]
            L = build_L(out["diag_raw"], out["off"], eps=float(mcfg.get("diag_eps", 1e-3)))
            Q = build_Q(L, eps=float(mcfg.get("q_eps", 1e-4)))

            pts = _nucleus_surface_points(
                xy=xy,
                z_center=z_nuc,
                rho2d=rho2d,
                beta=float(zcfg.get("beta", 1.0)),
                theta_samples=int(contain_cfg.get("theta_samples", 72)),
                s_samples=int(contain_cfg.get("s_samples", 17)),
                rho_interp=str(contain_cfg.get("rho_interp", "linear_periodic")),
            )
            cxy = xy + shift
            c = torch.cat([cxy, z_cell.unsqueeze(1)], dim=1)
            w = pts - c.unsqueeze(1)
            phi = torch.einsum("nki,nij,nkj->nk", w, Q, w)
            over = torch.clamp(phi - 1.0, min=0.0)
            out_rate.extend(torch.mean((phi > 1.0).float(), dim=1).detach().cpu().numpy().tolist())
            den = torch.clamp(torch.sum((phi > 1.0).float(), dim=1), min=1.0)
            out_mag.extend((torch.sum(over, dim=1) / den).detach().cpu().numpy().tolist())

            evals = torch.linalg.eigvalsh(Q)
            evals = torch.clamp(evals, min=1e-9)
            axes = torch.rsqrt(evals)
            rmin = axes.min(dim=1).values
            rmax = axes.max(dim=1).values
            q = rmin / torch.clamp(axes.sum(dim=1), min=1e-9)
            gamma = rmin / torch.clamp(rmax, min=1e-9)
            q_all.extend(q.detach().cpu().numpy().tolist())
            aspect_all.extend(gamma.detach().cpu().numpy().tolist())

            Qinv = torch.linalg.inv(Q)
            ez = torch.tensor([0.0, 0.0, 1.0], dtype=Q.dtype, device=Q.device).view(1, 3, 1)
            rz = torch.sqrt(torch.clamp(torch.bmm(torch.bmm(ez.transpose(1, 2).expand(Q.shape[0], -1, -1), Qinv), ez.expand(Q.shape[0], -1, -1)).view(-1), min=1e-9))
            zratio = rz / torch.clamp(axes.sum(dim=1), min=1e-9)
            zratio_all.extend(zratio.detach().cpu().numpy().tolist())

            z_v = torch.clamp(z_min - z_nuc, min=0.0) + torch.clamp(z_nuc - z_max, min=0.0)
            zrange_violation_flag.extend((z_v > 0).float().detach().cpu().numpy().tolist())
            zrange_violation_mag.extend(z_v.detach().cpu().numpy().tolist())

            for bi in range(n_batch):
                zi = z_nuc[node_batch == bi]
                if zi.numel() == 0:
                    continue
                patch_zvar.append(float(torch.var(zi, unbiased=False).detach().cpu().item()))
                patch_zspan.append(float((zi.max() - zi.min()).detach().cpu().item()))

            pairs = unique_pairs(edge_src=edge_src, edge_dst=edge_dst)
            if pairs.numel() > 0:
                i = pairs[:, 0]
                j = pairs[:, 1]
                pair_batch = node_batch[i]
                ci = c[i]
                cj = c[j]
                Qi_inv = torch.linalg.inv(Q[i])
                Qj_inv = torch.linalg.inv(Q[j])
                vi = vtest.to(device=xy.device, dtype=xy.dtype).unsqueeze(0).expand(i.shape[0], -1, -1)
                si = torch.sqrt(torch.clamp(torch.einsum("pvi,pij,pvj->pv", vi, Qi_inv, vi), min=1e-6))
                sj = torch.sqrt(torch.clamp(torch.einsum("pvi,pij,pvj->pv", vi, Qj_inv, vi), min=1e-6))
                pi = torch.einsum("pi,vi->pv", ci, vtest.to(device=xy.device, dtype=xy.dtype))
                pj = torch.einsum("pi,vi->pv", cj, vtest.to(device=xy.device, dtype=xy.dtype))
                hi, li = pi + si, pi - si
                hj, lj = pj + sj, pj - sj
                sep = torch.maximum(lj - hi, li - hj)
                smax = sep.max(dim=1).values

                sep_mag = torch.clamp(float(pcfg.get("margin_sep", 0.2)) - smax, min=0.0)
                far_mag = torch.clamp(smax - float(pcfg.get("contact_band_high", 1.6)), min=0.0)
                sep_violation.extend((sep_mag > 0).float().detach().cpu().numpy().tolist())
                sep_violation_mag.extend(sep_mag.detach().cpu().numpy().tolist())
                contact_gap.extend(far_mag.detach().cpu().numpy().tolist())

                for bi in range(n_batch):
                    sb = sep_mag[pair_batch == bi]
                    fb = far_mag[pair_batch == bi]
                    patch_has_sep.append(1.0 if (sb.numel() > 0 and torch.any(sb > 0)) else 0.0)
                    patch_has_contact.append(1.0 if (fb.numel() > 0 and torch.any(fb > 0)) else 0.0)
            else:
                patch_has_sep.extend([0.0] * n_batch)
                patch_has_contact.extend([0.0] * n_batch)

    return {
        "mean_out_rate": _safe_mean(out_rate),
        "p95_out_rate": _safe_quantile(out_rate, 0.95),
        "fully_contained_ratio": _safe_mean([1.0 if x <= 0.0 else 0.0 for x in out_rate], default=0.0),
        "mean_out_mag": _safe_mean(out_mag),
        "mean_q": _safe_mean(q_all),
        "p05_q": _safe_quantile(q_all, 0.05),
        "flat_ratio": _safe_mean([1.0 if x < flat_q_thr else 0.0 for x in q_all], default=0.0),
        "mean_aspect": _safe_mean(aspect_all),
        "p05_aspect": _safe_quantile(aspect_all, 0.05),
        "mean_zratio": _safe_mean(zratio_all),
        "p05_zratio": _safe_quantile(zratio_all, 0.05),
        "sep_violation_ratio": _safe_mean(sep_violation),
        "mean_sep_violation": _safe_mean(sep_violation_mag, default=0.0),
        "too_far_ratio": _safe_mean([1.0 if x > 0 else 0.0 for x in contact_gap], default=0.0),
        "mean_contact_gap": _safe_mean(contact_gap),
        "patch_sep_conflict_ratio": _safe_mean(patch_has_sep),
        "patch_contact_conflict_ratio": _safe_mean(patch_has_contact),
        "mean_patch_zvar": _safe_mean(patch_zvar),
        "p05_patch_zvar": _safe_quantile(patch_zvar, 0.05),
        "mean_patch_zspan": _safe_mean(patch_zspan),
        "p05_patch_zspan": _safe_quantile(patch_zspan, 0.05),
        "zrange_violation_ratio": _safe_mean(zrange_violation_flag),
        "mean_zrange_violation": _safe_mean(zrange_violation_mag),
    }


def run_optuna_ellipsoid_local_packing_densityz(cfg: Dict[str, Any], run_id: str, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    ocfg = cfg["ellipsoid_local_packing_densityz_optuna"]
    experiment_name = str(ocfg.get("experiment_name", ocfg.get("study_name", "default")))
    dirs = ensure_ellipsoid_local_packing_densityz_optuna_dirs(run_root, experiment_name=experiment_name)

    base_z_dirs = run_root / "Ellipsoid_Local_Packing_DensityZ" / "Data"
    if not base_z_dirs.exists():
        raise FileNotFoundError(f"missing base data directory: {base_z_dirs}")

    split_df = select_split_indices(type("D", (), {"data": base_z_dirs}), stage="full")
    train_df = split_df["train"]
    val_df = split_df["val"]
    if train_df.empty or val_df.empty:
        raise RuntimeError("empty train/val split, cannot run optuna")

    train_ds = EllipsoidLocalPackingDensityZPatchDataset(index_df=train_df)
    val_ds = EllipsoidLocalPackingDensityZPatchDataset(index_df=val_df)

    alpha_sep = float(ocfg.get("objective", {}).get("alpha_sep", 1.0))
    beta_axis = float(ocfg.get("objective", {}).get("beta_axis", 1.0))
    zcfg = cfg["ellipsoid_local_packing_densityz"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pair_dirs = int(zcfg.get("pair", {}).get("test_dirs", zcfg["loss"].get("pair_test_dirs", 48)))
    vtest = fibonacci_sphere(pair_dirs).to(device)

    storage_path = dirs.study / "optuna_study.db"
    study_name = str(ocfg.get("study_name", f"ellipsoid_local_packing_densityz_{run_id}"))
    sampler = optuna.samplers.TPESampler(seed=int(ocfg.get("seed", cfg.get("seed", 42))))
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=int(ocfg.get("pruner_startup_trials", 5)),
        n_warmup_steps=int(ocfg.get("pruner_warmup_epochs", 3)),
    )
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage=f"sqlite:///{storage_path}",
        load_if_exists=True,
    )

    tcfg = zcfg["train"]
    epochs = int(ocfg.get("epochs_per_trial", 8))
    batch_size = int(ocfg.get("batch_size", tcfg.get("batch_size", 16)))
    num_workers = int(ocfg.get("num_workers", tcfg.get("num_workers", 4)))
    pin_memory = bool(device.type == "cuda" and bool(ocfg.get("pin_memory", tcfg.get("pin_memory", True))))
    prefetch_factor = int(max(2, ocfg.get("prefetch_factor", tcfg.get("prefetch_factor", 2))))
    eval_num_workers = int(ocfg.get("eval_num_workers", tcfg.get("eval_num_workers", 0)))
    eval_pin_memory = bool(device.type == "cuda" and bool(ocfg.get("eval_pin_memory", tcfg.get("eval_pin_memory", False))))
    lr = float(ocfg.get("lr", tcfg.get("lr", 1e-3)))
    weight_decay = float(ocfg.get("weight_decay", 0.0))

    trial_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        trial_cfg = _trial_cfg(cfg, trial)
        mcfg = trial_cfg["ellipsoid_local_packing_densityz"]["model"]
        model = EllipsoidMPNN(
            in_dim=int(trial_cfg["ellipsoid_local_packing_densityz"]["directions_2d"]) + 2,
            edge_dim=3,
            hidden_dim=int(mcfg["hidden_dim"]),
            layers=int(mcfg["layers"]),
            dropout=float(mcfg["dropout"]),
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_j = float("inf")
        best_row: Dict[str, Any] = {}
        for ep in range(1, epochs + 1):
            train_stats = _run_epoch(
                model=model,
                dataset=train_ds,
                batch_size=batch_size,
                max_patches=int(ocfg.get("max_patches_per_epoch", 0)),
                device=device,
                cfg=trial_cfg,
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
                    cfg=trial_cfg,
                    vtest=vtest,
                    optimizer=None,
                    num_workers=eval_num_workers,
                    pin_memory=eval_pin_memory,
                    prefetch_factor=prefetch_factor,
                )
            j = (
                float(val_stats["loss_contain3d"])
                + float(alpha_sep) * float(val_stats["loss_sep"])
                + float(beta_axis) * float(val_stats["loss_axis"])
            )
            trial.report(j, step=ep)
            if j < best_j:
                best_j = j
                best_row = {
                    "epoch": ep,
                    "train_loss_contain3d": train_stats["loss_contain3d"],
                    "train_loss_sep": train_stats["loss_sep"],
                    "train_loss_axis": train_stats["loss_axis"],
                    "val_loss_contain3d": val_stats["loss_contain3d"],
                    "val_loss_sep": val_stats["loss_sep"],
                    "val_loss_axis": val_stats["loss_axis"],
                }
            if trial.should_prune():
                raise optuna.TrialPruned()

        diag = _eval_diagnostics(
            model=model,
            dataset=val_ds,
            cfg=trial_cfg,
            device=device,
            batch_size=batch_size,
            num_workers=eval_num_workers,
            pin_memory=eval_pin_memory,
            prefetch_factor=prefetch_factor,
            vtest=vtest,
        )
        trial.set_user_attr("diagnostics", diag)
        row = {
            "trial_number": int(trial.number),
            "state": "COMPLETE",
            "objective_j": float(best_j),
            "objective_alpha_sep": float(alpha_sep),
            "objective_beta_axis": float(beta_axis),
            "lambda_contain3d": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_contain3d"]),
            "lambda_ncr": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_ncr"]),
            "lambda_axis": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_axis"]),
            "lambda_sep": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_sep"]),
            "lambda_contact": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_contact"]),
            "lambda_shift": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_shift"]),
            "lambda_zrange": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_zrange"]),
            "lambda_zspread": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_zspread"]),
            "lambda_densityz": float(trial_cfg["ellipsoid_local_packing_densityz"]["loss"]["lambda_densityz"]),
            **best_row,
            **diag,
        }
        trial_rows.append(row)
        (dirs.trials / f"trial_{int(trial.number):04d}.json").write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.info(
            "optuna trial=%d J=%.6f alpha=%.3f beta=%.3f lambdas(contain=%.4g,sep=%.4g,axis=%.4g,ncr=%.4g,contact=%.4g,shift=%.4g,zrange=%.4g,zspread=%.4g,densityz=%.4g)",
            int(trial.number),
            float(best_j),
            float(alpha_sep),
            float(beta_axis),
            row["lambda_contain3d"],
            row["lambda_sep"],
            row["lambda_axis"],
            row["lambda_ncr"],
            row["lambda_contact"],
            row["lambda_shift"],
            row["lambda_zrange"],
            row["lambda_zspread"],
            row["lambda_densityz"],
        )
        return best_j

    study.optimize(
        objective,
        n_trials=int(ocfg.get("n_trials", 30)),
        timeout=ocfg.get("timeout_s", None),
        n_jobs=int(ocfg.get("n_jobs", 1)),
        gc_after_trial=True,
        show_progress_bar=False,
    )

    trials_df = study.trials_dataframe(attrs=("number", "value", "params", "state", "user_attrs"))
    trials_csv = dirs.study / "optuna_trials.csv"
    trials_parquet = dirs.study / "optuna_trials.parquet"
    trials_df.to_csv(trials_csv, index=False)
    trials_df.to_parquet(trials_parquet, index=False)

    metrics_df = pd.DataFrame(trial_rows).sort_values(by="objective_j", ascending=True)
    metrics_csv = dirs.study / "optuna_trial_metrics.csv"
    metrics_parquet = dirs.study / "optuna_trial_metrics.parquet"
    metrics_df.to_csv(metrics_csv, index=False)
    metrics_df.to_parquet(metrics_parquet, index=False)

    best_trial = study.best_trial
    best_payload = {
        "study_name": study_name,
        "storage": f"sqlite:///{storage_path}",
        "best_trial_number": int(best_trial.number),
        "best_value": float(best_trial.value),
        "best_params": {k: float(v) for k, v in best_trial.params.items()},
        "best_diagnostics": dict(best_trial.user_attrs.get("diagnostics", {})),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / "optuna_best.json").write_text(json.dumps(best_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "study_name": study_name,
        "storage_path": str(storage_path),
        "n_trials_total": int(len(study.trials)),
        "n_trials_complete": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)),
        "n_trials_pruned": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)),
        "best_trial_number": int(best_trial.number),
        "best_value": float(best_trial.value),
        "best_params": {k: float(v) for k, v in best_trial.params.items()},
        "trials_csv": str(trials_csv),
        "trial_metrics_csv": str(metrics_csv),
        "best_json": str(dirs.meta / "optuna_best.json"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / "optuna_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
