from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import optuna
import pandas as pd
import torch

from ..ellipsoid_layer_continuation.model import EllipsoidMPNN
from ..ellipsoid_layer_continuation.train import (
    EllipsoidLayerContinuationPatchDataset,
    _run_epoch,
    select_split_indices,
)
from .io import ensure_ellipsoid_layer_continuation_optuna_dirs, resolve_run_root

LossStatKeys = (
    "loss_total",
    "loss_contain3d",
    "loss_ncr",
    "loss_iso",
    "loss_grow",
    "loss_sep",
    "loss_shift",
    "loss_zrange",
    "loss_zspread",
    "loss_layer",
)


def _trial_cfg(base_cfg: Dict[str, Any], trial: optuna.Trial) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    ocfg = cfg["ellipsoid_layer_continuation_optuna"]
    lcfg = cfg["ellipsoid_layer_continuation"]["loss"]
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
        if name == "lambda_iso":
            return float(lcfg.get("lambda_iso", lcfg.get("lambda_axis", 0.0)))
        return float(lcfg.get(name, 0.0))

    for name in [
        "lambda_contain3d",
        "lambda_ncr",
        "lambda_iso",
        "lambda_grow",
        "lambda_sep",
        "lambda_shift",
        "lambda_zrange",
        "lambda_zspread",
        "lambda_layer",
    ]:
        lcfg[name] = _suggest_lambda(name)

    return cfg


def _parse_objective(ocfg: Dict[str, Any]) -> Tuple[Literal["s_val", "legacy_j"], Dict[str, float]]:
    """Return (mode, weights) for validation scalar to minimize."""
    obj = dict(ocfg.get("objective", {}))
    mode = str(obj.get("mode", "")).strip().lower()
    if mode == "s_val" or "w_iso" in obj or "w_sep" in obj:
        return "s_val", {
            "w_contain3d": float(obj.get("w_contain3d", 1.0)),
            "w_iso": float(obj.get("w_iso", 500.0)),
            "w_sep": float(obj.get("w_sep", 10.0)),
            "w_zspread": float(obj.get("w_zspread", 0.0)),
        }
    return "legacy_j", {
        "alpha_sep": float(obj.get("alpha_sep", 1.0)),
        "beta_layer": float(obj.get("beta_layer", 1.0)),
    }


def _scalar_objective(
    mode: Literal["s_val", "legacy_j"],
    weights: Dict[str, float],
    val_stats: Dict[str, float],
) -> float:
    if mode == "s_val":
        s = (
            float(weights["w_contain3d"]) * float(val_stats["loss_contain3d"])
            + float(weights["w_iso"]) * float(val_stats["loss_iso"])
            + float(weights["w_sep"]) * float(val_stats["loss_sep"])
        )
        wzs = float(weights.get("w_zspread", 0.0))
        if wzs != 0.0:
            s += wzs * float(val_stats["loss_zspread"])
        return s
    return (
        float(val_stats["loss_contain3d"])
        + float(weights["alpha_sep"]) * float(val_stats["loss_sep"])
        + float(weights["beta_layer"]) * float(val_stats["loss_layer"])
    )


def _epoch_row(
    *,
    trial_number: int,
    epoch: int,
    objective_mode: str,
    objective_value: float,
    train_stats: Dict[str, float],
    val_stats: Dict[str, float],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "trial_number": int(trial_number),
        "epoch": int(epoch),
        "objective_mode": objective_mode,
        "objective_value": float(objective_value),
    }
    for k in LossStatKeys:
        row[f"train_{k}"] = float(train_stats[k])
        row[f"val_{k}"] = float(val_stats[k])
    return row


def _sync_top_models(
    dirs: Any,
    registry: List[Dict[str, Any]],
    k: int,
    logger: Any,
) -> None:
    """Keep copies of the best k checkpoints (lowest objective_value) under Top_Models/."""
    seen: Dict[int, Dict[str, Any]] = {}
    for item in registry:
        tn = int(item["trial_number"])
        val = float(item["objective_value"])
        path = Path(str(item["ckpt_path"]))
        if not path.is_file():
            continue
        if tn not in seen or val < float(seen[tn]["objective_value"]):
            seen[tn] = {"trial_number": tn, "objective_value": val, "ckpt_path": path}
    ranked = sorted(seen.values(), key=lambda x: float(x["objective_value"]))[: int(max(1, k))]
    for old in dirs.top_models.glob("rank_*.pt"):
        try:
            old.unlink()
        except OSError:
            pass
    for i, item in enumerate(ranked, start=1):
        src = Path(item["ckpt_path"])
        dst = dirs.top_models / (
            f"rank_{i:02d}_trial_{int(item['trial_number']):04d}_objective_{float(item['objective_value']):.8g}.pt"
        )
        shutil.copy2(src, dst)
    logger.info("optuna top_models synced k=%d (registry=%d unique=%d)", k, len(registry), len(seen))


def run_optuna_ellipsoid_layer_continuation(cfg: Dict[str, Any], run_id: str, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    ocfg = cfg["ellipsoid_layer_continuation_optuna"]
    experiment_name = str(ocfg.get("experiment_name", ocfg.get("study_name", "default")))
    dirs = ensure_ellipsoid_layer_continuation_optuna_dirs(run_root, experiment_name=experiment_name)

    base_data = run_root / "Ellipsoid_Layer_Continuation" / "Data"
    if not base_data.exists():
        raise FileNotFoundError(f"missing layer-continuation data directory: {base_data}")

    split_df = select_split_indices(type("D", (), {"data": base_data}), stage="full")
    train_df = split_df["train"]
    val_df = split_df["val"]
    if train_df.empty or val_df.empty:
        raise RuntimeError("empty train/val split, cannot run optuna")

    train_ds = EllipsoidLayerContinuationPatchDataset(index_df=train_df)
    val_ds = EllipsoidLayerContinuationPatchDataset(index_df=val_df)

    objective_mode, objective_weights = _parse_objective(ocfg)
    top_k = int(ocfg.get("top_k_models", 5))

    zcfg = cfg["ellipsoid_layer_continuation"]
    tcfg = zcfg["train"]
    mcfg = zcfg["model"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    storage_path = dirs.study / "optuna_study.db"
    study_name = str(ocfg.get("study_name", f"ellipsoid_layer_continuation_optuna_{run_id}"))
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

    epochs = int(ocfg.get("epochs_per_trial", 8))
    batch_size = int(ocfg.get("batch_size", tcfg.get("batch_size", 32)))
    lr = float(ocfg.get("lr", tcfg.get("lr", 1e-3)))
    weight_decay = float(ocfg.get("weight_decay", 0.0))

    num_workers = int(ocfg.get("num_workers", tcfg.get("num_workers", 4)))
    pin_memory = bool(device.type == "cuda" and bool(ocfg.get("pin_memory", tcfg.get("pin_memory", True))))
    prefetch_factor = int(max(2, ocfg.get("prefetch_factor", tcfg.get("prefetch_factor", 2))))
    eval_num_workers = int(ocfg.get("eval_num_workers", tcfg.get("eval_num_workers", 0)))
    eval_pin_memory = bool(device.type == "cuda" and bool(ocfg.get("eval_pin_memory", tcfg.get("eval_pin_memory", False))))

    trial_rows: List[Dict[str, Any]] = []
    top_registry: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        trial_cfg = _trial_cfg(cfg, trial)
        trial_mcfg = trial_cfg["ellipsoid_layer_continuation"]["model"]

        model = EllipsoidMPNN(
            in_dim=int(trial_cfg["ellipsoid_layer_continuation"]["directions_2d"]) + 2,
            edge_dim=3,
            hidden_dim=int(trial_mcfg["hidden_dim"]),
            layers=int(trial_mcfg["layers"]),
            dropout=float(trial_mcfg["dropout"]),
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_obj = float("inf")
        best_row: Dict[str, Any] = {}
        trial_ckpt_path = dirs.trial_models / f"trial_{int(trial.number):04d}_best.pt"
        epoch_rows: List[Dict[str, Any]] = []

        def _save_epoch_tables() -> None:
            if not epoch_rows:
                return
            epdf = pd.DataFrame(epoch_rows)
            stem = dirs.trials / f"trial_{int(trial.number):04d}_epoch_metrics"
            epdf.to_parquet(Path(str(stem) + ".parquet"), index=False)
            epdf.to_csv(Path(str(stem) + ".csv"), index=False)

        try:
            for ep in range(1, epochs + 1):
                train_stats = _run_epoch(
                    model=model,
                    dataset=train_ds,
                    batch_size=batch_size,
                    max_patches=int(ocfg.get("max_patches_per_epoch", 0)),
                    device=device,
                    cfg=trial_cfg,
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
                        optimizer=None,
                        num_workers=eval_num_workers,
                        pin_memory=eval_pin_memory,
                        prefetch_factor=prefetch_factor,
                    )

                j = _scalar_objective(objective_mode, objective_weights, val_stats)
                epoch_rows.append(
                    _epoch_row(
                        trial_number=int(trial.number),
                        epoch=ep,
                        objective_mode=objective_mode,
                        objective_value=j,
                        train_stats=train_stats,
                        val_stats=val_stats,
                    )
                )
                trial.report(j, step=ep)

                if j < best_obj:
                    best_obj = j
                    best_row = {
                        "epoch": ep,
                        "train_loss_contain3d": train_stats["loss_contain3d"],
                        "train_loss_iso": train_stats["loss_iso"],
                        "train_loss_sep": train_stats["loss_sep"],
                        "train_loss_layer": train_stats["loss_layer"],
                        "val_loss_contain3d": val_stats["loss_contain3d"],
                        "val_loss_iso": val_stats["loss_iso"],
                        "val_loss_sep": val_stats["loss_sep"],
                        "val_loss_layer": val_stats["loss_layer"],
                    }
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "cfg": trial_cfg,
                            "run_id": run_id,
                            "trial_number": int(trial.number),
                            "epoch": ep,
                            "objective_mode": objective_mode,
                            "objective_weights": objective_weights,
                            "objective_value": float(best_obj),
                        },
                        trial_ckpt_path,
                    )

                if trial.should_prune():
                    raise optuna.TrialPruned()

            row = {
                "trial_number": int(trial.number),
                "state": "COMPLETE",
                "objective_mode": objective_mode,
                "objective_value": float(best_obj),
                "trial_best_ckpt": str(trial_ckpt_path),
                "lambda_contain3d": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_contain3d"]),
                "lambda_ncr": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_ncr"]),
                "lambda_iso": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_iso"]),
                "lambda_grow": float(trial_cfg["ellipsoid_layer_continuation"]["loss"].get("lambda_grow", 0.0)),
                "lambda_sep": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_sep"]),
                "lambda_shift": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_shift"]),
                "lambda_zrange": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_zrange"]),
                "lambda_zspread": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_zspread"]),
                "lambda_layer": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_layer"]),
                **best_row,
            }
            trial_rows.append(row)
            (dirs.trials / f"trial_{int(trial.number):04d}.json").write_text(
                json.dumps(row, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if trial_ckpt_path.is_file():
                top_registry.append(
                    {
                        "trial_number": int(trial.number),
                        "objective_value": float(best_obj),
                        "ckpt_path": str(trial_ckpt_path),
                    }
                )
                _sync_top_models(dirs, top_registry, k=top_k, logger=logger)
            logger.info(
                "optuna trial=%d objective=%.6f mode=%s lambdas(contain=%.4g,ncr=%.4g,iso=%.4g,grow=%.4g,sep=%.4g,shift=%.4g,zrange=%.4g,zspread=%.4g,layer=%.4g)",
                int(trial.number),
                float(best_obj),
                objective_mode,
                row["lambda_contain3d"],
                row["lambda_ncr"],
                row["lambda_iso"],
                row["lambda_grow"],
                row["lambda_sep"],
                row["lambda_shift"],
                row["lambda_zrange"],
                row["lambda_zspread"],
                row["lambda_layer"],
            )
            return float(best_obj)
        except optuna.TrialPruned:
            row = {
                "trial_number": int(trial.number),
                "state": "PRUNED",
                "objective_mode": objective_mode,
                "objective_value": float(best_obj) if best_obj < float("inf") else float("nan"),
                "trial_best_ckpt": str(trial_ckpt_path) if trial_ckpt_path.is_file() else "",
                "lambda_contain3d": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_contain3d"]),
                "lambda_ncr": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_ncr"]),
                "lambda_iso": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_iso"]),
                "lambda_grow": float(trial_cfg["ellipsoid_layer_continuation"]["loss"].get("lambda_grow", 0.0)),
                "lambda_sep": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_sep"]),
                "lambda_shift": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_shift"]),
                "lambda_zrange": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_zrange"]),
                "lambda_zspread": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_zspread"]),
                "lambda_layer": float(trial_cfg["ellipsoid_layer_continuation"]["loss"]["lambda_layer"]),
                **best_row,
            }
            trial_rows.append(row)
            (dirs.trials / f"trial_{int(trial.number):04d}.json").write_text(
                json.dumps(row, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if trial_ckpt_path.is_file() and best_obj < float("inf"):
                top_registry.append(
                    {
                        "trial_number": int(trial.number),
                        "objective_value": float(best_obj),
                        "ckpt_path": str(trial_ckpt_path),
                    }
                )
                _sync_top_models(dirs, top_registry, k=top_k, logger=logger)
            raise
        finally:
            _save_epoch_tables()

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

    metrics_df = pd.DataFrame(trial_rows)
    if not metrics_df.empty and "objective_value" in metrics_df.columns:
        metrics_df = metrics_df.sort_values(by="objective_value", ascending=True, na_position="last")
    metrics_csv = dirs.study / "optuna_trial_metrics.csv"
    metrics_parquet = dirs.study / "optuna_trial_metrics.parquet"
    metrics_df.to_csv(metrics_csv, index=False)
    if not metrics_df.empty:
        metrics_df.to_parquet(metrics_parquet, index=False)

    epoch_parts = sorted(dirs.trials.glob("trial_*_epoch_metrics.parquet"))
    if epoch_parts:
        all_epoch = pd.concat([pd.read_parquet(p) for p in epoch_parts], ignore_index=True)
        all_epoch.to_parquet(dirs.study / "all_trials_epoch_metrics.parquet", index=False)
        all_epoch.to_csv(dirs.study / "all_trials_epoch_metrics.csv", index=False)

    try:
        best_trial = study.best_trial
        best_trial_num = int(best_trial.number)
        best_value = float(best_trial.value) if best_trial.value is not None else None
        best_params = {k: float(v) for k, v in best_trial.params.items()}
    except ValueError:
        best_trial_num = -1
        best_value = None
        best_params = {}
    src_trial_model = dirs.trial_models / f"trial_{best_trial_num:04d}_best.pt"
    best_model_path = dirs.best_model / "best_model.pt"
    if best_trial_num >= 0 and src_trial_model.exists():
        shutil.copy2(src_trial_model, best_model_path)

    storage_abs = storage_path.resolve()
    storage_url = f"sqlite:///{storage_abs.as_posix()}"
    study_backup = dirs.study / "optuna_study_snapshot.db"
    shutil.copy2(storage_path, study_backup)
    loader_payload = {
        "study_name": study_name,
        "storage_url": storage_url,
        "storage_path": str(storage_abs),
        "snapshot_db": str(study_backup),
        "reload_note": "Use optuna.load_study(study_name=..., storage=storage_url) with the same absolute path on this machine.",
    }
    (dirs.study / "optuna_study_loader.json").write_text(
        json.dumps(loader_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    best_payload = {
        "study_name": study_name,
        "storage": storage_url,
        "objective_mode": objective_mode,
        "objective_weights": {k: float(v) for k, v in objective_weights.items()},
        "best_trial_number": best_trial_num,
        "best_value": best_value,
        "best_params": best_params,
        "best_trial_model": str(src_trial_model) if best_trial_num >= 0 else None,
        "best_model": str(best_model_path) if best_model_path.exists() else None,
        "top_models_dir": str(dirs.top_models),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / "optuna_best.json").write_text(json.dumps(best_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "study_name": study_name,
        "storage_path": str(storage_path),
        "storage_url": storage_url,
        "study_snapshot_db": str(study_backup),
        "study_loader_json": str(dirs.study / "optuna_study_loader.json"),
        "n_trials_total": int(len(study.trials)),
        "n_trials_complete": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)),
        "n_trials_pruned": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)),
        "best_trial_number": best_trial_num,
        "best_value": best_value,
        "objective_mode": objective_mode,
        "best_params": best_params,
        "trials_csv": str(trials_csv),
        "trial_metrics_csv": str(metrics_csv),
        "all_epoch_metrics_parquet": str(dirs.study / "all_trials_epoch_metrics.parquet")
        if epoch_parts
        else None,
        "top_models_dir": str(dirs.top_models),
        "best_json": str(dirs.meta / "optuna_best.json"),
        "best_model": str(best_model_path) if best_model_path.exists() else None,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / "optuna_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
