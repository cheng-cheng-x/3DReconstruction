"""Train classifiers for BRACS downstream RoI classification (T3/T7).

Protocol (unchanged): per seed, tune on val -> refit on train+val -> save.
"""

from __future__ import annotations

import os
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Avoid over-subscription / rare hangs in OpenMP-backed sklearn paths on HPC.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC

from .io_utils import Dirs, load_config, map_project_path, setup_logging

LOGGER_NAME = "bracs.downstream_roi_cls_v1"

META_COLS = {"roi_key", "roi_id", "split", "class_dir", "label_7", "label_3", "n_nuclei"}


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> float:
    return float(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )


def _prepare_frame(
    df: pd.DataFrame, task: str, label_order: Sequence[str]
) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str]]:
    label_col = "label_3" if task == "T3" else "label_7"
    sub = df[df[label_col].astype(str).isin(label_order)].copy()
    feature_cols = [c for c in sub.columns if c not in META_COLS]
    X = sub[feature_cols].to_numpy(dtype=np.float64)
    y_raw = sub[label_col].astype(str).to_numpy()
    return sub, X, y_raw.tolist(), feature_cols


def _train_val_test_masks(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sp = df["split"].astype(str).to_numpy()
    return sp == "train", sp == "val", sp == "test"


def _fit_lr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    labels: List[str],
    C_grid: Sequence[float],
    seed: int,
    max_iter: int,
) -> Tuple[Pipeline, Dict[str, Any]]:
    best: Optional[Tuple[float, float]] = None
    for C in C_grid:
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="l2",
                        C=float(C),
                        solver="lbfgs",
                        max_iter=int(max_iter),
                        class_weight="balanced",
                        random_state=int(seed),
                    ),
                ),
            ]
        )
        pipe.fit(X_tr, y_tr)
        pred_va = pipe.predict(X_va)
        f1 = _macro_f1(np.asarray(y_va), pred_va, labels)
        if best is None or f1 > best[0]:
            best = (f1, float(C))
    assert best is not None
    f1_best, C_best = best
    X_tv = np.vstack([X_tr, X_va])
    y_tv = np.concatenate([np.asarray(y_tr), np.asarray(y_va)])
    final = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    penalty="l2",
                    C=float(C_best),
                    solver="lbfgs",
                    max_iter=int(max_iter),
                    class_weight="balanced",
                    random_state=int(seed),
                ),
            ),
        ]
    )
    final.fit(X_tv, y_tv)
    return final, {"best_C": C_best, "val_macro_f1": f1_best}


def _fit_linsvm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    labels: List[str],
    C_grid: Sequence[float],
    seed: int,
    max_iter: int,
) -> Tuple[Pipeline, Dict[str, Any]]:
    best: Optional[Tuple[float, float]] = None
    for C in C_grid:
        base = LinearSVC(
            C=float(C),
            class_weight="balanced",
            max_iter=int(max_iter),
            random_state=int(seed),
        )
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", clf),
            ]
        )
        pipe.fit(X_tr, y_tr)
        pred_va = pipe.predict(X_va)
        f1 = _macro_f1(np.asarray(y_va), pred_va, labels)
        if best is None or f1 > best[0]:
            best = (f1, float(C))
    assert best is not None
    f1_best, C_best = best

    X_tv = np.vstack([X_tr, X_va])
    y_tv = np.concatenate([np.asarray(y_tr), np.asarray(y_va)])
    base = LinearSVC(
        C=float(C_best),
        class_weight="balanced",
        max_iter=int(max_iter),
        random_state=int(seed),
    )
    clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    final = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )
    final.fit(X_tv, y_tv)
    return final, {"best_C": C_best, "val_macro_f1": f1_best}


def _fit_rbfsvm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    labels: List[str],
    C_grid: Sequence[float],
    gamma_grid: Sequence[Any],
    seed: int,
) -> Tuple[Pipeline, Dict[str, Any]]:
    best: Optional[Tuple[float, float, Any]] = None
    for C in C_grid:
        for gamma in gamma_grid:
            pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            C=float(C),
                            kernel="rbf",
                            gamma=gamma,
                            class_weight="balanced",
                            random_state=int(seed),
                        ),
                    ),
                ]
            )
            pipe.fit(X_tr, y_tr)
            pred_va = pipe.predict(X_va)
            f1 = _macro_f1(np.asarray(y_va), pred_va, labels)
            if best is None or f1 > best[0]:
                best = (f1, float(C), gamma)
    assert best is not None
    f1_best, C_best, g_best = best

    X_tv = np.vstack([X_tr, X_va])
    y_tv = np.concatenate([np.asarray(y_tr), np.asarray(y_va)])
    final = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                SVC(
                    C=float(C_best),
                    kernel="rbf",
                    gamma=g_best,
                    class_weight="balanced",
                    random_state=int(seed),
                ),
            ),
        ]
    )
    final.fit(X_tv, y_tv)
    return final, {"best_C": C_best, "best_gamma": g_best, "val_macro_f1": f1_best}


def _fit_knn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    labels: List[str],
    k_grid: Sequence[int],
) -> Tuple[Pipeline, Dict[str, Any]]:
    best: Optional[Tuple[float, int]] = None
    for k in k_grid:
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=int(k), weights="distance")),
            ]
        )
        pipe.fit(X_tr, y_tr)
        pred_va = pipe.predict(X_va)
        f1 = _macro_f1(np.asarray(y_va), pred_va, labels)
        if best is None or f1 > best[0]:
            best = (f1, int(k))
    assert best is not None
    f1_best, k_best = best

    X_tv = np.vstack([X_tr, X_va])
    y_tv = np.concatenate([np.asarray(y_tr), np.asarray(y_va)])
    final = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=int(k_best), weights="distance")),
        ]
    )
    final.fit(X_tv, y_tv)
    return final, {"best_k": int(k_best), "val_macro_f1": f1_best}


def _fit_rf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    labels: List[str],
    n_estimators: int,
    max_depth_grid: Sequence[Optional[int]],
    seed: int,
) -> Tuple[Pipeline, Dict[str, Any]]:
    best: Optional[Tuple[float, Optional[int]]] = None
    for md in max_depth_grid:
        clf = RandomForestClassifier(
            n_estimators=int(n_estimators),
            max_depth=None if md is None else int(md),
            class_weight="balanced",
            n_jobs=-1,
            random_state=int(seed),
        )
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", clf)])
        pipe.fit(X_tr, y_tr)
        pred_va = pipe.predict(X_va)
        f1 = _macro_f1(np.asarray(y_va), pred_va, labels)
        if best is None or f1 > best[0]:
            best = (f1, md)
    assert best is not None
    f1_best, md_best = best

    X_tv = np.vstack([X_tr, X_va])
    y_tv = np.concatenate([np.asarray(y_tr), np.asarray(y_va)])
    clf = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=None if md_best is None else int(md_best),
        class_weight="balanced",
        n_jobs=-1,
        random_state=int(seed),
    )
    final = Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", clf)])
    final.fit(X_tv, y_tv)
    return final, {"best_max_depth": md_best, "val_macro_f1": f1_best}


def _fit_hgbdt(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    labels: List[str],
    learning_rate_grid: Sequence[float],
    max_depth_grid: Sequence[Optional[int]],
    max_iter: int,
    early_stopping: bool,
    seed: int,
) -> Tuple[Pipeline, Dict[str, Any]]:
    # HGBDT in sklearn is more robust with integer-encoded targets.
    le = LabelEncoder()
    le.fit(list(labels))
    y_tr_i = le.transform(np.asarray(y_tr, dtype=str))
    y_va_i = le.transform(np.asarray(y_va, dtype=str))

    best: Optional[Tuple[float, float, Optional[int]]] = None
    for lr in learning_rate_grid:
        for md in max_depth_grid:
            clf = HistGradientBoostingClassifier(
                learning_rate=float(lr),
                max_depth=None if md is None else int(md),
                max_iter=int(max_iter),
                early_stopping=bool(early_stopping),
                random_state=int(seed),
            )
            pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", clf)])
            pipe.fit(X_tr, y_tr_i)
            pred_va_i = pipe.predict(X_va).astype(np.int64, copy=False)
            pred_va = le.inverse_transform(pred_va_i)
            f1 = _macro_f1(np.asarray(y_va, dtype=str), pred_va, labels)
            if best is None or f1 > best[0]:
                best = (f1, float(lr), md)
    assert best is not None
    f1_best, lr_best, md_best = best

    X_tv = np.vstack([X_tr, X_va])
    y_tv = np.concatenate([np.asarray(y_tr_i), np.asarray(y_va_i)])
    clf = HistGradientBoostingClassifier(
        learning_rate=float(lr_best),
        max_depth=None if md_best is None else int(md_best),
        max_iter=int(max_iter),
        early_stopping=bool(early_stopping),
        random_state=int(seed),
    )
    final = Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", clf)])
    final.fit(X_tv, y_tv)
    return final, {"best_learning_rate": lr_best, "best_max_depth": md_best, "val_macro_f1": f1_best}


def _fit_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    le: LabelEncoder,
    grid_n_est: Sequence[int],
    grid_depth: Sequence[int],
    seed: int,
    learning_rate: float,
    num_leaves: int,
    subsample: float,
    colsample_bytree: float,
    device_pref: str,
) -> Tuple[Any, Dict[str, Any]]:
    import lightgbm as lgb

    y_tr_i = le.transform(y_tr)
    y_va_i = le.transform(y_va)
    n_class = int(len(le.classes_))
    train_ds = lgb.Dataset(X_tr, label=y_tr_i, free_raw_data=True)
    valid_ds = lgb.Dataset(X_va, label=y_va_i, reference=train_ds, free_raw_data=True)

    def try_params(n_est: int, max_depth: int, use_gpu: bool) -> Tuple[float, Dict[str, Any], Any]:
        params: Dict[str, Any] = {
            "objective": "multiclass",
            "num_class": n_class,
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "subsample": float(subsample),
            "colsample_bytree": float(colsample_bytree),
            "min_data_in_leaf": 20,
            "verbosity": -1,
            "seed": int(seed),
            "metric": "multi_logloss",
        }
        if max_depth > 0:
            params["max_depth"] = int(max_depth)
        if use_gpu:
            params["device"] = "gpu"

        booster = lgb.train(
            params,
            train_ds,
            num_boost_round=int(n_est),
            valid_sets=[valid_ds],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        pred_va = booster.predict(X_va, num_iteration=booster.best_iteration)
        y_hat = le.inverse_transform(np.argmax(pred_va, axis=1))
        f1 = _macro_f1(np.asarray(y_va), y_hat, list(le.classes_))
        meta = {
            "n_estimators": int(n_est),
            "max_depth": int(max_depth),
            "best_iteration": int(booster.best_iteration),
            "device": "gpu" if use_gpu else "cpu",
        }
        return f1, meta, booster

    best = None
    use_gpu = device_pref == "gpu" or device_pref == "auto"
    for n_est in grid_n_est:
        for md in grid_depth:
            if use_gpu:
                try:
                    f1, meta, booster = try_params(n_est, md, use_gpu=True)
                except Exception:
                    if device_pref == "gpu":
                        raise
                    f1, meta, booster = try_params(n_est, md, use_gpu=False)
            else:
                f1, meta, booster = try_params(n_est, md, use_gpu=False)
            if best is None or f1 > best[0]:
                best = (f1, meta, booster)
    assert best is not None
    f1_best, meta_best, booster_best = best
    meta_best["val_macro_f1"] = f1_best

    # Refit on train+val with winning structure / rounds (no test leakage).
    X_tv = np.vstack([X_tr, X_va])
    y_tv_i = le.transform(np.concatenate([np.asarray(y_tr), np.asarray(y_va)]))
    n_class = int(len(le.classes_))
    train_ds = lgb.Dataset(X_tv, label=y_tv_i, free_raw_data=True)
    params_ref: Dict[str, Any] = {
        "objective": "multiclass",
        "num_class": n_class,
        "learning_rate": float(learning_rate),
        "num_leaves": int(num_leaves),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "min_data_in_leaf": 20,
        "verbosity": -1,
        "seed": int(seed),
    }
    md = int(meta_best["max_depth"])
    if md > 0:
        params_ref["max_depth"] = md
    if str(meta_best.get("device")) == "gpu":
        params_ref["device"] = "gpu"
    rounds = int(max(1, meta_best.get("best_iteration", 100)))
    booster_final = lgb.train(params_ref, train_ds, num_boost_round=rounds)
    return booster_final, meta_best


def _mlp_train(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    le: LabelEncoder,
    *,
    hidden: Sequence[int],
    dropout: float,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    batch_size: int,
    patience: int,
    seed: int,
) -> Tuple[Dict[str, Any], Any, StandardScaler, SimpleImputer]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_t = scaler.fit_transform(imputer.fit_transform(X_tr))
    X_va_t = scaler.transform(imputer.transform(X_va))

    y_tr_i = le.transform(y_tr).astype(np.int64)
    y_va_i = le.transform(y_va).astype(np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_in = int(X_tr_t.shape[1])
    n_class = int(len(le.classes_))

    layers: List[nn.Module] = []
    prev = n_in
    for h in hidden:
        layers.append(nn.Linear(prev, int(h)))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(float(dropout)))
        prev = int(h)
    layers.append(nn.Linear(prev, n_class))
    model = nn.Sequential(*layers).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(max_epochs))

    ds = TensorDataset(torch.from_numpy(X_tr_t).float(), torch.from_numpy(y_tr_i))
    dl = DataLoader(ds, batch_size=int(batch_size), shuffle=True, drop_last=False)

    best_f1 = -1.0
    best_state = None
    bad = 0
    for ep in range(int(max_epochs)):
        model.train()
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            logits_va = model(torch.from_numpy(X_va_t).float().to(device)).cpu().numpy()
        y_hat = le.inverse_transform(np.argmax(logits_va, axis=1))
        f1 = _macro_f1(np.asarray(y_va), y_hat, list(le.classes_))
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(patience):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    meta = {"val_macro_f1": float(best_f1), "epochs_trained": ep + 1, "device": str(device)}
    bundle = {
        "model_state": model.state_dict(),
        "classes": list(le.classes_),
        "hidden": list(hidden),
        "n_in": int(n_in),
        "n_class": int(n_class),
        "dropout": float(dropout),
    }
    return bundle, meta, scaler, imputer


def run_train(cfg_path: Path) -> Dict[str, Any]:
    raw = load_config(cfg_path)
    out_root = map_project_path(Path(raw["out_root"]).expanduser()).resolve()
    dirs = Dirs.make(out_root)
    logger = setup_logging(dirs.logs, LOGGER_NAME)

    label_7_order = [str(x) for x in raw.get("label_7_order", [])]
    label_3_order = [str(x) for x in raw.get("label_3_order", [])]
    seeds = [int(s) for s in raw.get("seeds", [0, 1, 2])]

    enabled_models = [str(x) for x in raw.get("models", {}).get("enabled", ["lr", "mlp"])]
    include_mlp = bool(raw.get("models", {}).get("include_mlp", True))
    include_gbdt_legacy = bool(raw.get("models", {}).get("include_gbdt", False))

    lr_cfg = raw.get("lr", {})
    lr_C_grid = [float(x) for x in lr_cfg.get("C_grid", [0.01, 0.1, 1.0, 10.0])]
    lr_max_iter = int(lr_cfg.get("max_iter", 4000))

    linsvm_cfg = raw.get("linsvm", {})
    linsvm_C_grid = [float(x) for x in linsvm_cfg.get("C_grid", [0.01, 0.1, 1.0, 10.0])]
    linsvm_max_iter = int(linsvm_cfg.get("max_iter", 5000))

    rbf_cfg = raw.get("rbfsvm", {})
    rbf_C_grid = [float(x) for x in rbf_cfg.get("C_grid", [0.5, 1.0, 5.0])]
    rbf_gamma_grid: List[Any] = list(rbf_cfg.get("gamma_grid", ["scale", 0.01]))
    rbf_enable_features = [str(x) for x in rbf_cfg.get("enable_features", ["f2d", "f3d", "all"])]

    knn_cfg = raw.get("knn", {})
    knn_k_grid = [int(x) for x in knn_cfg.get("k_grid", [5, 15, 31])]

    rf_cfg = raw.get("rf", {})
    rf_n_estimators = int(rf_cfg.get("n_estimators", 500))
    rf_max_depth_grid = [
        None if x is None else int(x) for x in rf_cfg.get("max_depth_grid", [None, 16])
    ]

    hgbdt_cfg = raw.get("hgbdt", {})
    hgbdt_lr_grid = [float(x) for x in hgbdt_cfg.get("learning_rate_grid", [0.05, 0.1])]
    hgbdt_max_depth_grid = [
        None if x is None else int(x) for x in hgbdt_cfg.get("max_depth_grid", [None, 6])
    ]
    hgbdt_max_iter = int(hgbdt_cfg.get("max_iter", 500))
    hgbdt_early_stopping = bool(hgbdt_cfg.get("early_stopping", True))

    mlp_cfg = raw.get("mlp", {})

    paths: Dict[str, Path] = {
        "f2d": dirs.features / "roi_features_f2d.parquet",
        "f3d": dirs.features / "roi_features_f3d.parquet",
        "all": dirs.features / "roi_features_all.parquet",
        "f2d_vol": dirs.features / "roi_features_f2d_vol.parquet",
        "f2d_ecc": dirs.features / "roi_features_f2d_ecc.parquet",
        "f2d_pack": dirs.features / "roi_features_f2d_pack.parquet",
    }
    dim_cfg = raw.get("dim_control") or {}
    if bool(dim_cfg.get("enable", False)):
        paths["f2d_dummy"] = dirs.features / "roi_features_f2d_dummy.parquet"

    summary: Dict[str, Any] = {
        "stage": "train",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs": [],
    }
    t0 = time.perf_counter()

    for task in ("T3", "T7"):
        labels = label_3_order if task == "T3" else label_7_order
        for fkey, pqt in paths.items():
            if not pqt.is_file():
                raise FileNotFoundError(f"missing feature parquet: {pqt}")
            df = pd.read_parquet(pqt)
            sub, X, y_list, feature_cols = _prepare_frame(df, task, labels)
            m_tr, m_va, _m_te = _train_val_test_masks(sub)
            X_tr, y_tr = X[m_tr], np.asarray(y_list)[m_tr]
            X_va, y_va = X[m_va], np.asarray(y_list)[m_va]

            le = LabelEncoder()
            le.fit(labels)

            # Only true ablations (subset augments) skip heavy models; f2d_dummy is full-dim control.
            is_ablation = str(fkey) in {"f2d_vol", "f2d_ecc", "f2d_pack"}
            for seed in seeds:
                for model in enabled_models:
                    if model == "rbfsvm" and fkey not in set(rbf_enable_features):
                        continue
                    if is_ablation and model not in {"lr", "rf", "hgbdt"}:
                        continue

                    if model == "lr":
                        pipe, meta = _fit_lr(
                            X_tr, y_tr, X_va, y_va, list(le.classes_), lr_C_grid, seed, lr_max_iter
                        )
                        out = dirs.models / f"lr_{task}_{fkey}_seed{seed}.joblib"
                        joblib.dump({"pipeline": pipe, "label_encoder": le, "feature_cols": feature_cols}, out)
                        (dirs.meta / f"train_lr_{task}_{fkey}_seed{seed}.json").write_text(
                            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                        )
                        summary["runs"].append(
                            {"model": "lr", "task": task, "feature": fkey, "seed": seed, "artifact": str(out)}
                        )
                        logger.info("saved %s", out)

                    elif model == "linsvm":
                        pipe, meta = _fit_linsvm(
                            X_tr,
                            y_tr,
                            X_va,
                            y_va,
                            list(le.classes_),
                            linsvm_C_grid,
                            seed,
                            linsvm_max_iter,
                        )
                        out = dirs.models / f"linsvm_{task}_{fkey}_seed{seed}.joblib"
                        joblib.dump({"pipeline": pipe, "label_encoder": le, "feature_cols": feature_cols}, out)
                        (dirs.meta / f"train_linsvm_{task}_{fkey}_seed{seed}.json").write_text(
                            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                        )
                        summary["runs"].append(
                            {"model": "linsvm", "task": task, "feature": fkey, "seed": seed, "artifact": str(out)}
                        )
                        logger.info("saved %s", out)

                    elif model == "rbfsvm":
                        pipe, meta = _fit_rbfsvm(
                            X_tr,
                            y_tr,
                            X_va,
                            y_va,
                            list(le.classes_),
                            rbf_C_grid,
                            rbf_gamma_grid,
                            seed,
                        )
                        out = dirs.models / f"rbfsvm_{task}_{fkey}_seed{seed}.joblib"
                        joblib.dump({"pipeline": pipe, "label_encoder": le, "feature_cols": feature_cols}, out)
                        (dirs.meta / f"train_rbfsvm_{task}_{fkey}_seed{seed}.json").write_text(
                            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                        )
                        summary["runs"].append(
                            {"model": "rbfsvm", "task": task, "feature": fkey, "seed": seed, "artifact": str(out)}
                        )
                        logger.info("saved %s", out)

                    elif model == "knn":
                        pipe, meta = _fit_knn(X_tr, y_tr, X_va, y_va, list(le.classes_), knn_k_grid)
                        out = dirs.models / f"knn_{task}_{fkey}_seed{seed}.joblib"
                        joblib.dump({"pipeline": pipe, "label_encoder": le, "feature_cols": feature_cols}, out)
                        (dirs.meta / f"train_knn_{task}_{fkey}_seed{seed}.json").write_text(
                            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                        )
                        summary["runs"].append(
                            {"model": "knn", "task": task, "feature": fkey, "seed": seed, "artifact": str(out)}
                        )
                        logger.info("saved %s", out)

                    elif model == "rf":
                        pipe, meta = _fit_rf(
                            X_tr,
                            y_tr,
                            X_va,
                            y_va,
                            list(le.classes_),
                            rf_n_estimators,
                            rf_max_depth_grid,
                            seed,
                        )
                        out = dirs.models / f"rf_{task}_{fkey}_seed{seed}.joblib"
                        joblib.dump({"pipeline": pipe, "label_encoder": le, "feature_cols": feature_cols}, out)
                        (dirs.meta / f"train_rf_{task}_{fkey}_seed{seed}.json").write_text(
                            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                        )
                        summary["runs"].append(
                            {"model": "rf", "task": task, "feature": fkey, "seed": seed, "artifact": str(out)}
                        )
                        logger.info("saved %s", out)

                    elif model == "hgbdt":
                        pipe, meta = _fit_hgbdt(
                            X_tr,
                            y_tr,
                            X_va,
                            y_va,
                            list(le.classes_),
                            hgbdt_lr_grid,
                            hgbdt_max_depth_grid,
                            hgbdt_max_iter,
                            hgbdt_early_stopping,
                            seed,
                        )
                        out = dirs.models / f"hgbdt_{task}_{fkey}_seed{seed}.joblib"
                        joblib.dump({"pipeline": pipe, "label_encoder": le, "feature_cols": feature_cols}, out)
                        (dirs.meta / f"train_hgbdt_{task}_{fkey}_seed{seed}.json").write_text(
                            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                        )
                        summary["runs"].append(
                            {"model": "hgbdt", "task": task, "feature": fkey, "seed": seed, "artifact": str(out)}
                        )
                        logger.info("saved %s", out)

                    elif model == "mlp":
                        if not include_mlp:
                            continue
                        if is_ablation:
                            continue
                        bundle, meta_mlp, scaler, imputer = _mlp_train(
                            X_tr,
                            y_tr,
                            X_va,
                            y_va,
                            le,
                            hidden=[int(h) for h in mlp_cfg.get("hidden", [256, 128])],
                            dropout=float(mlp_cfg.get("dropout", 0.3)),
                            lr=float(mlp_cfg.get("lr", 1e-3)),
                            weight_decay=float(mlp_cfg.get("weight_decay", 1e-4)),
                            max_epochs=int(mlp_cfg.get("max_epochs", 30)),
                            batch_size=int(mlp_cfg.get("batch_size", 4096)),
                            patience=int(mlp_cfg.get("patience", 5)),
                            seed=seed,
                        )
                        out_pt = dirs.models / f"mlp_{task}_{fkey}_seed{seed}.pt"
                        torch_save = {
                            "bundle": bundle,
                            "scaler": scaler,
                            "imputer": imputer,
                            "label_encoder": le,
                            "feature_cols": feature_cols,
                        }
                        import torch

                        torch.save(torch_save, out_pt)
                        (dirs.meta / f"train_mlp_{task}_{fkey}_seed{seed}.json").write_text(
                            json.dumps(meta_mlp, indent=2) + "\n", encoding="utf-8"
                        )
                        summary["runs"].append(
                            {"model": "mlp", "task": task, "feature": fkey, "seed": seed, "artifact": str(out_pt)}
                        )
                        logger.info("saved %s", out_pt)

            if fkey == "all" and include_gbdt_legacy:
                logger.warning("legacy LightGBM path enabled, but not executed in v3 suite.")

    # --- sanity: LR on nc_ratio_mean only ---
    if bool(raw.get("models", {}).get("include_sanity_nc_ratio", True)):
        df3 = pd.read_parquet(paths["f3d"])
        if "nc_ratio_mean" not in df3.columns:
            logger.warning("sanity skipped: nc_ratio_mean missing in f3d table")
        else:
            for task in ("T3", "T7"):
                labels = label_3_order if task == "T3" else label_7_order
                label_col = "label_3" if task == "T3" else "label_7"
                d0 = df3[df3[label_col].astype(str).isin(labels)].copy()
                X0 = d0[["nc_ratio_mean"]].to_numpy(dtype=np.float64)
                y0 = d0[label_col].astype(str).to_numpy()
                m_tr, m_va, m_te = _train_val_test_masks(d0)
                le = LabelEncoder()
                le.fit(labels)
                for seed in seeds:
                    pipe, meta_lr = _fit_lr(
                        X0[m_tr],
                        y0[m_tr],
                        X0[m_va],
                        y0[m_va],
                        list(le.classes_),
                        lr_C_grid,
                        seed,
                        lr_max_iter,
                    )
                    out_j = dirs.models / f"lr_{task}_sanity_seed{seed}.joblib"
                    joblib.dump(
                        {"pipeline": pipe, "label_encoder": le, "feature_cols": ["nc_ratio_mean"]}, out_j
                    )
                    (dirs.meta / f"train_lr_{task}_sanity_seed{seed}.json").write_text(
                        json.dumps(meta_lr, indent=2) + "\n", encoding="utf-8"
                    )
                    summary["runs"].append(
                        {"model": "lr", "task": task, "feature": "sanity", "seed": seed, "artifact": str(out_j)}
                    )

    summary["elapsed_s"] = round(time.perf_counter() - t0, 3)
    (dirs.meta / "train_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("train done elapsed=%.1fs", summary["elapsed_s"])
    return summary
