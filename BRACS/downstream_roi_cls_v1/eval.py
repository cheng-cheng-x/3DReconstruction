"""Evaluate saved models on the held-out test split; write metrics + figures."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

from .io_utils import Dirs, load_config, map_project_path, setup_logging

LOGGER_NAME = "bracs.downstream_roi_cls_v1"

META_COLS = {"roi_key", "roi_id", "split", "class_dir", "label_7", "label_3", "n_nuclei"}


def _paths_map(dirs: Dirs, *, include_f2d_dummy: bool = False) -> Dict[str, Path]:
    m: Dict[str, Path] = {
        "f2d": dirs.features / "roi_features_f2d.parquet",
        "f3d": dirs.features / "roi_features_f3d.parquet",
        "all": dirs.features / "roi_features_all.parquet",
        "f2d_vol": dirs.features / "roi_features_f2d_vol.parquet",
        "f2d_ecc": dirs.features / "roi_features_f2d_ecc.parquet",
        "f2d_pack": dirs.features / "roi_features_f2d_pack.parquet",
        "sanity": dirs.features / "roi_features_f3d.parquet",
    }
    if include_f2d_dummy:
        m["f2d_dummy"] = dirs.features / "roi_features_f2d_dummy.parquet"
    return m


def _prepare_test(
    df: pd.DataFrame, task: str, label_order: List[str], feature_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    label_col = "label_3" if task == "T3" else "label_7"
    sub = df[df["split"].astype(str) == "test"]
    sub = sub[sub[label_col].astype(str).isin(label_order)]
    # Stable order for paired tests across different feature parquet tables.
    if "roi_key" in sub.columns:
        sub = sub.sort_values("roi_key", kind="mergesort")
    y = sub[label_col].astype(str).to_numpy()
    X = sub[feature_cols].to_numpy(dtype=np.float64)
    return X, y, sub[label_col].to_numpy()


def _metrics_block(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    f1_per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out["per_class_f1"] = {lab: float(v) for lab, v in zip(labels, f1_per)}
    return out


def _plot_cm(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], out_png: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True",
        xlabel="Predicted",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="w" if cm[i, j] > thresh else "k")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _f1_macro(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))


def _plot_permimp_barh(
    names: List[str],
    import_mean: np.ndarray,
    import_std: np.ndarray,
    out_png: Path,
    *,
    title: str,
    top_k: int = 20,
) -> None:
    order = np.argsort(-import_mean)[: int(top_k)]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        [names[i] for i in order[::-1]],
        import_mean[order[::-1]],
        xerr=import_std[order[::-1]],
        color="#4C78A8",
        alpha=0.9,
    )
    ax.set_title(title)
    ax.set_xlabel("Permutation importance (Δmacro-F1)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _heatmap(
    mat: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    out_png: Path,
    *,
    title: str,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(1.2 * len(col_labels) + 3, 0.6 * len(row_labels) + 2))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(row_labels)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = "nan" if not np.isfinite(v) else f"{v:.3f}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if np.isfinite(v) and v < 0.5 else "black", fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

def _predict_sklearn(blob: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    pipe = blob["pipeline"]
    y_hat = pipe.predict(X)
    # Some estimators (e.g. HGBDT) may be trained on integer-encoded targets.
    if isinstance(y_hat, np.ndarray) and y_hat.dtype.kind in {"i", "u"}:
        le = blob.get("label_encoder", None)
        if le is not None:
            try:
                return le.inverse_transform(y_hat.astype(np.int64, copy=False))
            except Exception:
                return y_hat
    return y_hat


def _build_mlp_from_bundle(bundle: Dict[str, Any], device: str):
    import torch
    import torch.nn as nn

    n_in = int(bundle["n_in"])
    n_class = int(bundle["n_class"])
    hidden = [int(h) for h in bundle["hidden"]]
    dropout = float(bundle["dropout"])
    layers: List[nn.Module] = []
    prev = n_in
    for h in hidden:
        layers.append(nn.Linear(prev, int(h)))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        prev = int(h)
    layers.append(nn.Linear(prev, n_class))
    model = nn.Sequential(*layers)
    model.load_state_dict(bundle["model_state"])
    model.to(device)
    model.eval()
    return model


def _predict_mlp(blob: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    imputer = blob["imputer"]
    scaler = blob["scaler"]
    le: Any = blob["label_encoder"]
    bundle = blob["bundle"]
    Xt = scaler.transform(imputer.transform(X))
    model = _build_mlp_from_bundle(bundle, device)
    with torch.no_grad():
        logits = model(torch.from_numpy(Xt).float().to(device)).cpu().numpy()
    return le.inverse_transform(np.argmax(logits, axis=1))


def _parse_joblib_name(p: Path) -> Optional[Tuple[str, str, str, int]]:
    # {model}_{task}_{feature}_seed{seed}.joblib
    m = re.match(r"([a-z0-9]+)_([A-Za-z0-9]+)_([a-z0-9_]+)_seed(\d+)\.joblib$", p.name)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3), int(m.group(4))


def _parse_mlp_name(p: Path) -> Optional[Tuple[str, str, int]]:
    m = re.match(r"mlp_([A-Za-z0-9]+)_([a-z0-9]+)_seed(\d+)\.pt$", p.name)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def _paired_bootstrap_diff(
    y_true: np.ndarray,
    y_hat_a: np.ndarray,
    y_hat_b: np.ndarray,
    labels: Sequence[str],
    *,
    n_bootstrap: int,
    seed: int = 0,
) -> Dict[str, float]:
    rng = np.random.default_rng(int(seed))
    n = int(len(y_true))
    diffs = np.empty(int(n_bootstrap), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        f1a = _f1_macro(y_true[idx], y_hat_a[idx], labels)
        f1b = _f1_macro(y_true[idx], y_hat_b[idx], labels)
        diffs[b] = f1a - f1b
    ci_low, ci_high = np.quantile(diffs, [0.025, 0.975])
    p = float(np.mean(diffs <= 0.0) * 2.0)
    p = float(min(1.0, max(0.0, p)))
    return {
        "delta_mean": float(np.mean(diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p),
    }


def _write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def run_eval(cfg_path: Path) -> Dict[str, Any]:
    raw = load_config(cfg_path)
    out_root = map_project_path(Path(raw["out_root"]).expanduser()).resolve()
    dirs = Dirs.make(out_root)
    logger = setup_logging(dirs.logs, LOGGER_NAME)

    label_7_order = [str(x) for x in raw.get("label_7_order", [])]
    label_3_order = [str(x) for x in raw.get("label_3_order", [])]
    seeds = [int(s) for s in raw.get("seeds", [0, 1, 2])]
    enabled_models = [str(x) for x in raw.get("models", {}).get("enabled", [])]
    dim_cfg = raw.get("dim_control") or {}
    paths = _paths_map(dirs, include_f2d_dummy=bool(dim_cfg.get("enable", False)))

    summary: Dict[str, Any] = {"stage": "eval", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "items": []}
    t0 = time.perf_counter()

    # Load feature tables once per fkey (eval is often I/O bound).
    df_by_fkey: Dict[str, pd.DataFrame] = {}
    for fkey, pq in paths.items():
        if pq.is_file():
            df_by_fkey[fkey] = pd.read_parquet(pq)

    # --- sklearn models saved as joblib ---
    for p in sorted(dirs.models.glob("*.joblib")):
        parsed = _parse_joblib_name(p)
        if not parsed:
            continue
        model, task, fkey, seed = parsed
        if enabled_models and model not in enabled_models and model != "lr":
            # Always allow legacy/sanity LR artifacts to be evaluated if present.
            continue
        if seeds and int(seed) not in set(seeds):
            continue
        if fkey not in df_by_fkey:
            logger.warning("skip eval %s: missing parquet for %s", p.name, fkey)
            continue
        labels = label_3_order if task == "T3" else label_7_order
        df = df_by_fkey[fkey]
        blob = joblib.load(p)
        feat_cols = list(blob["feature_cols"])
        X_te, y_te, _ = _prepare_test(df, task, labels, feat_cols)
        if len(y_te) == 0:
            continue
        y_hat = _predict_sklearn(blob, X_te)
        mb = _metrics_block(y_te, y_hat, labels)
        summary["items"].append({"model": model, "task": task, "feature": fkey, "seed": int(seed), **mb})
        if int(seed) == 0 and fkey in {"f2d", "f3d", "all"}:
            _plot_cm(
                y_te,
                y_hat,
                labels,
                dirs.figs / f"cm_{task}_{model}_{fkey}.png",
                title=f"{task} {model} {fkey} (test, seed=0)",
            )

    # --- MLP (torch .pt) ---
    for p in sorted(dirs.models.glob("mlp_*.pt")):
        parsed = _parse_mlp_name(p)
        if not parsed:
            continue
        task, fkey, seed = parsed
        if seeds and int(seed) not in set(seeds):
            continue
        if enabled_models and "mlp" not in enabled_models:
            continue
        if fkey not in df_by_fkey:
            continue
        labels = label_3_order if task == "T3" else label_7_order
        df = df_by_fkey[fkey]
        try:
            blob = torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(p, map_location="cpu")
        feat_cols = list(blob["feature_cols"])
        X_te, y_te, _ = _prepare_test(df, task, labels, feat_cols)
        if len(y_te) == 0:
            continue
        y_hat = _predict_mlp(blob, X_te)
        mb = _metrics_block(y_te, y_hat, labels)
        summary["items"].append({"model": "mlp", "task": task, "feature": fkey, "seed": int(seed), **mb})
        if int(seed) == 0 and fkey in {"f2d", "f3d", "all"}:
            _plot_cm(
                y_te,
                y_hat,
                labels,
                dirs.figs / f"cm_{task}_mlp_{fkey}.png",
                title=f"{task} MLP {fkey} (test, seed=0)",
            )

    # Aggregate mean/std per (model, task, feature)
    agg_rows: List[Dict[str, Any]] = []
    sdf = pd.DataFrame(summary["items"])
    if len(sdf):
        for keys, g in sdf.groupby(["model", "task", "feature"]):
            model, task, feature = keys
            agg_rows.append(
                {
                    "model": model,
                    "task": task,
                    "feature": feature,
                    "n_seeds": int(len(g)),
                    "macro_f1_mean": float(g["macro_f1"].mean()),
                    "macro_f1_std": float(g["macro_f1"].std(ddof=0)),
                    "weighted_f1_mean": float(g["weighted_f1"].mean()),
                    "balanced_accuracy_mean": float(g["balanced_accuracy"].mean()),
                }
            )
    summary["aggregate"] = agg_rows
    summary["elapsed_s"] = round(time.perf_counter() - t0, 3)

    for row in agg_rows:
        fn = dirs.metrics / f"metrics_{row['task']}_{row['model']}_{row['feature']}.json"
        sub = sdf[(sdf["model"] == row["model"]) & (sdf["task"] == row["task"]) & (sdf["feature"] == row["feature"])]
        payload = {
            "task": row["task"],
            "model": row["model"],
            "feature": row["feature"],
            "per_seed": sub.to_dict(orient="records"),
            "summary": row,
        }
        fn.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # --- Ablation table + heatmap ---
    if len(sdf):
        feats_order = ["f2d", "f2d_dummy", "f3d", "all", "f2d_vol", "f2d_ecc", "f2d_pack"]
        if not bool(dim_cfg.get("enable", False)):
            feats_order = [c for c in feats_order if c != "f2d_dummy"]
        models_order = [m for m in ["lr", "linsvm", "rbfsvm", "knn", "rf", "hgbdt", "mlp"] if (not enabled_models or m in enabled_models)]
        # Build table cells as "mean±std"
        tab = (
            sdf.groupby(["task", "model", "feature"])["macro_f1"]
            .agg(["mean", "std"])
            .reset_index()
        )
        tab["cell"] = tab["mean"].map(lambda x: f"{x:.4f}") + " ± " + tab["std"].fillna(0.0).map(lambda x: f"{x:.4f}")
        piv = tab.pivot_table(index=["task", "model"], columns="feature", values="cell", aggfunc="first")
        for f in feats_order:
            if f not in piv.columns:
                piv[f] = ""
        piv = piv[feats_order]
        out_csv = dirs.metrics / "ablation_table.csv"
        piv.reset_index().to_csv(out_csv, index=False)

        # Heatmap per task (numeric mean)
        num = (
            sdf.groupby(["task", "model", "feature"])["macro_f1"]
            .mean()
            .reset_index()
            .pivot_table(index="model", columns="feature", values="macro_f1", aggfunc="first")
        )
        for task in ["T3", "T7"]:
            subm = num.loc[num.index.intersection(models_order)] if len(num) else num
            if "task" in sdf.columns:
                # rebuild per task numeric
                num_task = (
                    sdf[sdf["task"] == task]
                    .groupby(["model", "feature"])["macro_f1"]
                    .mean()
                    .reset_index()
                    .pivot_table(index="model", columns="feature", values="macro_f1", aggfunc="first")
                )
                num_task = num_task.reindex(index=models_order)
                for f in feats_order:
                    if f not in num_task.columns:
                        num_task[f] = np.nan
                num_task = num_task[feats_order]
                mat = num_task.to_numpy(dtype=np.float64)
                _heatmap(
                    mat,
                    row_labels=list(num_task.index),
                    col_labels=feats_order,
                    out_png=dirs.figs / f"ablation_heatmap_{task}.png",
                    title=f"Ablation heatmap ({task}) macro-F1 mean",
                    vmin=float(np.nanmin(mat)) if np.isfinite(mat).any() else None,
                    vmax=float(np.nanmax(mat)) if np.isfinite(mat).any() else None,
                )

    # --- Permutation importance (seed=0 only, feature=all) ---
    eval_cfg = raw.get("eval", {})
    pi_cfg = eval_cfg.get("permutation_importance", {})
    pi_models = [str(x) for x in pi_cfg.get("models", ["lr", "rf", "hgbdt", "mlp"])]
    pi_feature = str(pi_cfg.get("feature", "all"))
    pi_repeats = int(pi_cfg.get("n_repeats", 20))
    pi_n_jobs = int(pi_cfg.get("n_jobs", 8))
    if pi_feature in df_by_fkey:
        df_all = df_by_fkey[pi_feature]
        for task in ("T3", "T7"):
            labels = label_3_order if task == "T3" else label_7_order
            for model in pi_models:
                if enabled_models and model not in enabled_models:
                    continue
                if model == "mlp":
                    p = dirs.models / f"mlp_{task}_{pi_feature}_seed0.pt"
                    if not p.is_file():
                        continue
                    try:
                        blob = torch.load(p, map_location="cpu", weights_only=False)
                    except TypeError:
                        blob = torch.load(p, map_location="cpu")
                    feat_cols = list(blob["feature_cols"])
                    X_te, y_te, _ = _prepare_test(df_all, task, labels, feat_cols)
                    if len(y_te) == 0:
                        continue
                    base_hat = _predict_mlp(blob, X_te)
                    base_f1 = _f1_macro(y_te, base_hat, labels)
                    rng = np.random.default_rng(0)
                    imps = []
                    for j in range(X_te.shape[1]):
                        deltas = []
                        for _r in range(pi_repeats):
                            Xp = X_te.copy()
                            idx = rng.permutation(len(Xp))
                            Xp[:, j] = Xp[idx, j]
                            hat = _predict_mlp(blob, Xp)
                            deltas.append(base_f1 - _f1_macro(y_te, hat, labels))
                        imps.append((float(np.mean(deltas)), float(np.std(deltas, ddof=0))))
                    imp_mean = np.array([x[0] for x in imps], dtype=np.float64)
                    imp_std = np.array([x[1] for x in imps], dtype=np.float64)
                    out_png = dirs.figs / f"permimp_{task}_mlp_{pi_feature}.png"
                    _plot_permimp_barh(
                        feat_cols,
                        imp_mean,
                        imp_std,
                        out_png,
                        title=f"Permutation importance (MLP, {task}, {pi_feature}, seed=0)",
                        top_k=20,
                    )
                    out_csv = dirs.metrics / f"permimp_{task}_mlp_{pi_feature}.csv"
                    pd.DataFrame({"feature": feat_cols, "importance_mean": imp_mean, "importance_std": imp_std}).sort_values(
                        "importance_mean", ascending=False
                    ).to_csv(out_csv, index=False)
                else:
                    p = dirs.models / f"{model}_{task}_{pi_feature}_seed0.joblib"
                    if not p.is_file():
                        continue
                    blob = joblib.load(p)
                    feat_cols = list(blob["feature_cols"])
                    X_te, y_te, _ = _prepare_test(df_all, task, labels, feat_cols)
                    if len(y_te) == 0:
                        continue
                    pipe = blob["pipeline"]
                    le_blob = blob.get("label_encoder", None)

                    def _score(est, X, y):
                        yhat = est.predict(X)
                        if isinstance(yhat, np.ndarray) and yhat.dtype.kind in {"i", "u"} and le_blob is not None:
                            yhat = le_blob.inverse_transform(yhat.astype(np.int64, copy=False))
                        return _f1_macro(np.asarray(y, dtype=str), np.asarray(yhat, dtype=str), labels)

                    r = permutation_importance(
                        pipe,
                        X_te,
                        y_te,
                        n_repeats=pi_repeats,
                        scoring=_score,
                        random_state=0,
                        n_jobs=pi_n_jobs,
                    )
                    imp_mean = np.asarray(r.importances_mean, dtype=np.float64)
                    imp_std = np.asarray(r.importances_std, dtype=np.float64)
                    out_png = dirs.figs / f"permimp_{task}_{model}_{pi_feature}.png"
                    _plot_permimp_barh(
                        feat_cols,
                        imp_mean,
                        imp_std,
                        out_png,
                        title=f"Permutation importance ({model}, {task}, {pi_feature}, seed=0)",
                        top_k=20,
                    )
                    out_csv = dirs.metrics / f"permimp_{task}_{model}_{pi_feature}.csv"
                    pd.DataFrame({"feature": feat_cols, "importance_mean": imp_mean, "importance_std": imp_std}).sort_values(
                        "importance_mean", ascending=False
                    ).to_csv(out_csv, index=False)

    # --- Paired bootstrap significance (seed=0): configurable feature pairs ---
    sig_cfg = eval_cfg.get("significance", {})
    sig_models = [str(x) for x in sig_cfg.get("models", ["lr", "linsvm", "rbfsvm", "knn", "rf", "hgbdt", "mlp"])]
    sig_n_boot = int(sig_cfg.get("n_bootstrap", 1000))
    pairs_raw = sig_cfg.get("compare_pairs") or sig_cfg.get("pairs")
    if pairs_raw:
        sig_pairs: List[Tuple[str, str]] = [tuple(str(x) for x in p) for p in pairs_raw]  # type: ignore[misc]
    else:
        sig_pairs = [("all", str(sig_cfg.get("compare_vs", "f2d")))]

    for task in ("T3", "T7"):
        labels = label_3_order if task == "T3" else label_7_order
        for hi, lo in sig_pairs:
            if hi not in df_by_fkey or lo not in df_by_fkey:
                logger.warning("skip significance %s vs %s: missing parquet", hi, lo)
                continue
            df_hi = df_by_fkey[hi]
            df_lo = df_by_fkey[lo]
            rows_sig: List[Dict[str, Any]] = []
            for model in sig_models:
                if enabled_models and model not in enabled_models:
                    continue
                if model == "mlp":
                    p_hi = dirs.models / f"mlp_{task}_{hi}_seed0.pt"
                    p_lo = dirs.models / f"mlp_{task}_{lo}_seed0.pt"
                    if not p_hi.is_file() or not p_lo.is_file():
                        continue
                    try:
                        b_hi = torch.load(p_hi, map_location="cpu", weights_only=False)
                    except TypeError:
                        b_hi = torch.load(p_hi, map_location="cpu")
                    try:
                        b_lo = torch.load(p_lo, map_location="cpu", weights_only=False)
                    except TypeError:
                        b_lo = torch.load(p_lo, map_location="cpu")
                    X_hi, y_te, _ = _prepare_test(df_hi, task, labels, list(b_hi["feature_cols"]))
                    X_lo, y_te2, _ = _prepare_test(df_lo, task, labels, list(b_lo["feature_cols"]))
                    if len(y_te) == 0 or len(y_te2) == 0 or len(y_te) != len(y_te2):
                        continue
                    yhat_hi = _predict_mlp(b_hi, X_hi)
                    yhat_lo = _predict_mlp(b_lo, X_lo)
                else:
                    p_hi = dirs.models / f"{model}_{task}_{hi}_seed0.joblib"
                    p_lo = dirs.models / f"{model}_{task}_{lo}_seed0.joblib"
                    if not p_hi.is_file() or not p_lo.is_file():
                        continue
                    b_hi = joblib.load(p_hi)
                    b_lo = joblib.load(p_lo)
                    X_hi, y_te, _ = _prepare_test(df_hi, task, labels, list(b_hi["feature_cols"]))
                    X_lo, y_te2, _ = _prepare_test(df_lo, task, labels, list(b_lo["feature_cols"]))
                    if len(y_te) == 0 or len(y_te2) == 0 or len(y_te) != len(y_te2):
                        continue
                    yhat_hi = _predict_sklearn(b_hi, X_hi)
                    yhat_lo = _predict_sklearn(b_lo, X_lo)

                stats = _paired_bootstrap_diff(
                    y_te, yhat_hi, yhat_lo, labels, n_bootstrap=sig_n_boot, seed=0
                )
                rows_sig.append({"model": model, "seed": 0, **stats})
            if not rows_sig:
                continue
            df_sig = pd.DataFrame(rows_sig)
            slug = f"{hi}_vs_{lo}"
            _write_csv_atomic(dirs.metrics / f"significance_{task}_{slug}.csv", df_sig)
            if (hi, lo) == ("all", "f2d"):
                _write_csv_atomic(dirs.metrics / f"significance_{task}.csv", df_sig)

    if bool(dim_cfg.get("enable", False)):
        from .dimctrl_plots import write_dimctrl_figures

        for p in write_dimctrl_figures(dirs.metrics, dirs.figs, dim_enabled=True):
            logger.info("saved %s", p)

    (dirs.meta / "eval_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("eval done elapsed=%.1fs items=%d", summary["elapsed_s"], len(summary["items"]))
    return summary
