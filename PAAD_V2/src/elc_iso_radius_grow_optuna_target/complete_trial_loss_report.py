"""Post-study reports: top-k complete trials loss table + λ vs val-loss sensitivity.

Only **COMPLETE** trials are included (excludes PRUNED / FAIL — i.e. no
median-pruner early cut). Outputs live under::

    <experiment_root>/Visualizations_Optuna/<viz_bundle>/

alongside the generic Optuna Plotly bundle from ``visualize.py``.

For each trial, **lambda share** columns are also written::

    ``{lambda_*}_share`` = ``lambda_* / sum_j lambda_j``

where the sum runs over the nine Optuna-sampled loss weights in
``LOSS_TO_LAMBDA`` (finite values ≥ 0 only in the denominator). This gives a
**weight budget proportion** comparable across trials even when absolute
λ scales differ.

Additionally, **λ relative to contain3d** columns ``{lambda_*}_rel_c3d``::

    ``{lambda_*}_rel_c3d`` = ``lambda_* / lambda_contain3d``

so ``lambda_contain3d`` is anchored at **1** per trial (NaN if
``lambda_contain3d`` is missing or ≤ 0). The main λ-vs-loss grid and the
long-form ``lambda_value_rel_c3d`` column use this normalization.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import optuna
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..elc_iso_radius_grow_optuna.io import ensure_elc_iso_radius_grow_optuna_dirs, resolve_run_root

# Val loss column in epoch_metrics / naming aligned with optimize._epoch_row
LOSS_KEYS = (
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

# (val_loss suffix without val_ prefix conceptually) -> lambda hyperparameter name in trial JSON / params
LOSS_TO_LAMBDA: Tuple[Tuple[str, str], ...] = (
    ("loss_contain3d", "lambda_contain3d"),
    ("loss_ncr", "lambda_ncr"),
    ("loss_iso", "lambda_iso"),
    ("loss_grow", "lambda_grow"),
    ("loss_sep", "lambda_sep"),
    ("loss_shift", "lambda_shift"),
    ("loss_zrange", "lambda_zrange"),
    ("loss_zspread", "lambda_zspread"),
    ("loss_layer", "lambda_layer"),
)


def _vcfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return dict((cfg.get("elc_iso_radius_grow_optuna_target") or {}).get("visualization") or {})


def _plotlyjs_mode(cfg: Dict[str, Any]) -> str:
    return str(_vcfg(cfg).get("include_plotlyjs", "cdn"))


def _sanitize_bundle(s: str | None, default: str) -> str:
    raw = (s or "").strip() or default
    raw = re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw).strip("._-") or "bundle"
    return raw[:160]


def _load_study(dirs: Any, cfg: Dict[str, Any]) -> optuna.Study:
    ocfg = cfg.get("elc_iso_radius_grow_optuna_target") or {}
    summary_path = dirs.meta / "optuna_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        study_name = str(summary.get("study_name", ocfg.get("study_name", "")))
    else:
        study_name = str(ocfg.get("study_name", ""))
    if not study_name:
        raise RuntimeError("missing study_name (YAML or Meta/optuna_summary.json)")
    db = dirs.study / "optuna_study.db"
    if not db.is_file():
        raise FileNotFoundError(f"optuna DB not found: {db}")
    return optuna.load_study(
        study_name=study_name,
        storage=f"sqlite:///{db.resolve().as_posix()}",
    )


def _read_trial_summary_json(dirs: Any, trial_number: int) -> Optional[Dict[str, Any]]:
    p = dirs.trials / f"trial_{int(trial_number):04d}.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_best_epoch_row(dirs: Any, trial_number: int, best_epoch: Optional[int]) -> Optional[pd.Series]:
    stem = dirs.trials / f"trial_{int(trial_number):04d}_epoch_metrics.parquet"
    if not stem.is_file():
        return None
    try:
        ep = pd.read_parquet(stem)
    except Exception:
        return None
    if ep.empty:
        return None
    if best_epoch is not None and "epoch" in ep.columns:
        m = ep[ep["epoch"] == int(best_epoch)]
        if not m.empty:
            return m.iloc[0]
    if "objective_value" in ep.columns:
        return ep.sort_values("objective_value", ascending=True).iloc[0]
    return ep.iloc[-1]


def _complete_trials_frame(study: optuna.Study, dirs: Any) -> pd.DataFrame:
    """One row per COMPLETE trial: objective, lambdas, val losses at best-obj epoch."""
    rows: List[Dict[str, Any]] = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        if t.value is None:
            continue
        js = _read_trial_summary_json(dirs, int(t.number))
        best_ep: Optional[int] = None
        if js and str(js.get("state", "")).upper() == "COMPLETE":
            best_ep = int(js["epoch"]) if js.get("epoch") is not None else None

        ser = _read_best_epoch_row(dirs, int(t.number), best_ep)
        if ser is None:
            # Fall back: objective + params; val losses only if present in trial JSON
            row = {
                "trial_number": int(t.number),
                "objective_value": float(t.value),
                "epoch": best_ep,
                "data_source": "sqlite_params_json_partial",
            }
            if js:
                for lk, _lam in LOSS_TO_LAMBDA:
                    vk = f"val_{lk}"
                    if vk in js:
                        row[vk] = float(js[vk])
                for _lk, lam in LOSS_TO_LAMBDA:
                    if lam in js:
                        row[lam] = float(js[lam])
            for _lk, lam in LOSS_TO_LAMBDA:
                if lam not in row and lam in (t.params or {}):
                    row[lam] = float(t.params[lam])
            rows.append(row)
            continue

        row = {
            "trial_number": int(t.number),
            "objective_value": float(t.value),
            "epoch": int(ser["epoch"]) if "epoch" in ser.index else best_ep,
            "data_source": "epoch_metrics_parquet",
        }
        for lk in LOSS_KEYS:
            col = f"val_{lk}"
            if col in ser.index:
                row[col] = float(ser[col])
        # Lambdas live in trial JSON / Optuna params (not in epoch_metrics rows).
        for _lk, lam in LOSS_TO_LAMBDA:
            if js and lam in js:
                row[lam] = float(js[lam])
            elif lam in (t.params or {}):
                row[lam] = float(t.params[lam])
            else:
                row[lam] = float("nan")
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _lambda_columns_present(df: pd.DataFrame) -> List[str]:
    return [lam for _, lam in LOSS_TO_LAMBDA if lam in df.columns]


def _add_lambda_share_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Append ``{lambda_xxx}_share`` = lambda_xxx / sum_k max(lambda_k, 0) per row."""
    out = df.copy()
    lam_cols = _lambda_columns_present(out)
    if not lam_cols:
        return out
    mat = out[lam_cols].apply(pd.to_numeric, errors="coerce")
    pos = mat.clip(lower=0).fillna(0.0)
    denom = pos.sum(axis=1).replace(0.0, float("nan"))
    for lam in lam_cols:
        out[f"{lam}_share"] = pos[lam] / denom
    return out


def _add_lambda_rel_contain3d_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Append ``{lambda_xxx}_rel_c3d`` = lambda_xxx / lambda_contain3d (anchor contain3d = 1)."""
    out = df.copy()
    base = "lambda_contain3d"
    if base not in out.columns:
        return out
    denom = pd.to_numeric(out[base], errors="coerce")
    denom = denom.where(denom > 0, other=float("nan"))
    for _, lam in LOSS_TO_LAMBDA:
        if lam not in out.columns:
            continue
        out[f"{lam}_rel_c3d"] = pd.to_numeric(out[lam], errors="coerce") / denom
    return out


def run_complete_trial_loss_report(
    cfg: Dict[str, Any],
    run_id: str,
    experiment_name: str,
    viz_bundle: str | None,
    top_k: int,
    logger: Any,
) -> Dict[str, Any]:
    """Write top-k table + lambda sensitivity figures for COMPLETE trials only."""
    t0 = time.perf_counter()
    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_elc_iso_radius_grow_optuna_dirs(run_root, experiment_name=experiment_name)
    default_bundle = "complete_only_top20_loss_table_and_lambda_sensitivity"
    bundle = _sanitize_bundle(viz_bundle, default_bundle)
    out_dir = dirs.root / "Visualizations_Optuna" / bundle
    out_dir.mkdir(parents=True, exist_ok=True)
    include_plotlyjs = _plotlyjs_mode(cfg)

    study = _load_study(dirs, cfg)
    df = _complete_trials_frame(study, dirs)
    if df.empty:
        raise RuntimeError(
            "no COMPLETE trials with recoverable epoch metrics (check Trials/trial_*_epoch_metrics.parquet)"
        )

    df = df.sort_values("objective_value", ascending=True, na_position="last").reset_index(drop=True)
    df = _add_lambda_share_columns(df)
    df = _add_lambda_rel_contain3d_columns(df)
    top = df.head(int(max(1, top_k))).copy()
    top_path = out_dir / f"top{int(max(1, top_k))}_complete_trials_final_val_losses.csv"
    top.to_csv(top_path, index=False)

    # --- Wide table figure (top-k) ---
    loss_cols = [f"val_{lk}" for lk in LOSS_KEYS if f"val_{lk}" in top.columns]
    lam_cols = [lam for _, lam in LOSS_TO_LAMBDA if lam in top.columns]
    rel_cols = [f"{lam}_rel_c3d" for lam in lam_cols if f"{lam}_rel_c3d" in top.columns]
    share_cols = [f"{lam}_share" for lam in lam_cols if f"{lam}_share" in top.columns]
    show_cols = ["trial_number", "objective_value", "epoch"] + lam_cols + rel_cols + share_cols + loss_cols
    show_cols = [c for c in show_cols if c in top.columns]
    tbl = go.Figure(
        data=[
            go.Table(
                header=dict(values=show_cols, font=dict(size=11), align="left"),
                cells=dict(
                    values=[top[c].astype(str).tolist() for c in show_cols],
                    align="left",
                    font=dict(size=10),
                ),
            )
        ]
    )
    tbl.update_layout(
        title=(
            f"Top {int(max(1, top_k))} COMPLETE trials (no pruned): final val losses @ best-objective epoch "
            "(λ_*_rel_c3d = λ_* / λ_contain3d, contain3d anchor = 1)"
        ),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    tbl_html = out_dir / f"top{int(max(1, top_k))}_complete_trials_val_loss_table.html"
    tbl.write_html(str(tbl_html), include_plotlyjs=include_plotlyjs, full_html=True)

    # --- Lambda vs val loss: one subplot per (loss, lambda) pair, all COMPLETE trials ---
    n = len(LOSS_TO_LAMBDA)
    n_cols = 3
    n_rows = (n + n_cols - 1) // n_cols
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=[f"{lk}<br>vs {lam}/λ_c3d" for lk, lam in LOSS_TO_LAMBDA],
        vertical_spacing=0.09,
        horizontal_spacing=0.06,
    )
    for i, (lk, lam) in enumerate(LOSS_TO_LAMBDA):
        r = i // n_cols + 1
        c = i % n_cols + 1
        vx = f"val_{lk}"
        rel_col = f"{lam}_rel_c3d"
        if vx not in df.columns or rel_col not in df.columns:
            continue
        use = df[[rel_col, vx, "trial_number", "objective_value", lam]].dropna(subset=[rel_col, vx])
        if use.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=use[rel_col],
                y=use[vx],
                mode="markers",
                marker=dict(size=8, opacity=0.65),
                text=use["trial_number"].astype(str),
                name=f"{lk}",
                showlegend=False,
                hovertemplate=(
                    f"{rel_col}=%{{x}}<br>{lam}=%{{customdata}}<br>{vx}=%{{y}}<br>trial=%{{text}}<extra></extra>"
                ),
                customdata=use[lam],
            ),
            row=r,
            col=c,
        )
        xv = use[rel_col].astype(float)
        pos = xv > 0
        spread = float(xv.max() - xv.min()) if len(xv) > 0 else 0.0
        xtype = (
            "log"
            if bool(pos.all())
            and len(use) > 1
            and spread > 1e-12
            else "linear"
        )
        fig.update_xaxes(title_text=f"{lam} / λ_contain3d", row=r, col=c, type=xtype)
        fig.update_yaxes(title_text=vx, row=r, col=c)
    fig.update_layout(
        title_text=(
            "COMPLETE trials only: λ / λ_contain3d (contain3d = 1) vs final val loss @ best-objective epoch"
        ),
        height=320 * n_rows + 80,
        margin=dict(t=100),
    )
    sc_html = out_dir / "complete_trials_lambda_vs_val_loss_grid.html"
    fig.write_html(str(sc_html), include_plotlyjs=include_plotlyjs, full_html=True)

    # Long-form CSV for the second analysis (all complete trials)
    long_rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        tn = int(row["trial_number"])
        for lk, lam in LOSS_TO_LAMBDA:
            vx = f"val_{lk}"
            if vx not in row.index or lam not in row.index:
                continue
            if pd.isna(row[lam]) or pd.isna(row[vx]):
                continue
            rel_col = f"{lam}_rel_c3d"
            lam_rel = float(row[rel_col]) if rel_col in row.index and not pd.isna(row.get(rel_col, float("nan"))) else float("nan")
            long_rows.append(
                {
                    "trial_number": tn,
                    "objective_value": float(row["objective_value"]),
                    "loss_component": lk,
                    "lambda_name": lam,
                    "lambda_value": float(row[lam]),
                    "lambda_value_rel_c3d": lam_rel,
                    "val_loss": float(row[vx]),
                }
            )
    long_df = pd.DataFrame(long_rows)
    long_path = out_dir / "complete_trials_lambda_val_loss_long.csv"
    long_df.to_csv(long_path, index=False)

    # --- Lambda *share* vs val loss (same layout; x = λ_i / Σλ over the nine weights) ---
    n2 = len(LOSS_TO_LAMBDA)
    n_cols2 = 3
    n_rows2 = (n2 + n_cols2 - 1) // n_cols2
    fig_share = make_subplots(
        rows=n_rows2,
        cols=n_cols2,
        subplot_titles=[f"{lk}<br>vs {lam}_share" for lk, lam in LOSS_TO_LAMBDA],
        vertical_spacing=0.09,
        horizontal_spacing=0.06,
    )
    for i, (lk, lam) in enumerate(LOSS_TO_LAMBDA):
        r = i // n_cols2 + 1
        c = i % n_cols2 + 1
        vx = f"val_{lk}"
        share_col = f"{lam}_share"
        if vx not in df.columns or share_col not in df.columns:
            continue
        use2 = df[[share_col, vx, "trial_number", "objective_value", lam]].dropna(subset=[share_col, vx])
        if use2.empty:
            continue
        fig_share.add_trace(
            go.Scatter(
                x=use2[share_col],
                y=use2[vx],
                mode="markers",
                marker=dict(size=8, opacity=0.65),
                text=use2["trial_number"].astype(str),
                name=f"{lk}-share",
                showlegend=False,
                hovertemplate=(
                    f"{share_col}=%{{x:.4f}}<br>{vx}=%{{y}}<br>{lam}=%{{customdata}}<br>trial=%{{text}}<extra></extra>"
                ),
                customdata=use2[lam],
            ),
            row=r,
            col=c,
        )
        fig_share.update_xaxes(title_text=f"{lam} / Σλ", row=r, col=c, range=[-0.02, 1.02])
        fig_share.update_yaxes(title_text=vx, row=r, col=c)
    fig_share.update_layout(
        title_text=(
            "COMPLETE trials only: λ weight *share* (λ_i / Σλ over nine searched lambdas) "
            "vs final val loss @ best-objective epoch"
        ),
        height=320 * n_rows2 + 100,
        margin=dict(t=120),
    )
    share_html = out_dir / "complete_trials_lambda_share_vs_val_loss_grid.html"
    fig_share.write_html(str(share_html), include_plotlyjs=include_plotlyjs, full_html=True)

    long_share_rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        tn = int(row["trial_number"])
        for lk, lam in LOSS_TO_LAMBDA:
            vx = f"val_{lk}"
            sc = f"{lam}_share"
            if vx not in row.index or sc not in row.index:
                continue
            if pd.isna(row[sc]) or pd.isna(row[vx]):
                continue
            lam_v = float(row[lam]) if lam in row.index and not pd.isna(row[lam]) else float("nan")
            long_share_rows.append(
                {
                    "trial_number": tn,
                    "objective_value": float(row["objective_value"]),
                    "loss_component": lk,
                    "lambda_name": lam,
                    "lambda_value": lam_v,
                    "lambda_share": float(row[sc]),
                    "val_loss": float(row[vx]),
                }
            )
    long_share_df = pd.DataFrame(long_share_rows)
    long_share_path = out_dir / "complete_trials_lambda_share_val_loss_long.csv"
    long_share_df.to_csv(long_share_path, index=False)

    meta = {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "viz_bundle": bundle,
        "top_k": int(max(1, top_k)),
        "n_complete_trials_in_study": int(
            sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
        ),
        "n_rows_recovered": int(len(df)),
        "output_dir": str(out_dir.resolve()),
        "note": "Rows are Optuna COMPLETE trials only (PRUNED excluded). Losses read from trial_XXXX_epoch_metrics at best-objective epoch when parquet exists.",
        "lambda_share_definition": "lambda_i_share = max(lambda_i,0) / sum_k max(lambda_k,0) over the nine LOSS_TO_LAMBDA weights; NaN if denominator is 0.",
        "lambda_rel_contain3d_definition": (
            "lambda_i_rel_c3d = lambda_i / lambda_contain3d per trial (contain3d anchor = 1); "
            "NaN if lambda_contain3d is missing or <= 0. The λ-vs-loss grid and long CSV use this scale."
        ),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "complete_trial_loss_report_manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # index.html tiny navigator
    idx = out_dir / "index.html"
    idx.write_text(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"/><title>Complete-trial loss digest</title></head>
<body>
<h1>Complete trials only — loss digest</h1>
<p>{meta["note"]}</p>
<ul>
<li><a href="{tbl_html.name}">Top {int(max(1, top_k))} table (interactive)</a></li>
<li><a href="{sc_html.name}">λ / λ_contain3d (contain3d = 1) vs val loss (grid)</a></li>
<li><a href="{share_html.name}">λ *share* (λ_i/Σλ) vs val loss (grid)</a></li>
<li><a href="{top_path.name}">Top-{int(max(1, top_k))} CSV</a></li>
<li><a href="{long_path.name}">Long-form CSV (λ absolute × components)</a></li>
<li><a href="{long_share_path.name}">Long-form CSV (λ share × components)</a></li>
</ul>
<pre>{json.dumps(meta, indent=2, ensure_ascii=False)}</pre>
</body></html>""",
        encoding="utf-8",
    )

    logger.info(
        "optuna complete-trial loss report: exp=%s bundle=%s n_complete=%d top_csv=%s",
        experiment_name,
        bundle,
        meta["n_rows_recovered"],
        str(top_path),
    )
    return {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "viz_bundle": bundle,
        "output_dir": str(out_dir.resolve()),
        "top_csv": str(top_path.resolve()),
        "top_table_html": str(tbl_html.resolve()),
        "lambda_grid_html": str(sc_html.resolve()),
        "lambda_share_grid_html": str(share_html.resolve()),
        "long_csv": str(long_path.resolve()),
        "long_share_csv": str(long_share_path.resolve()),
        "manifest_json": str((out_dir / "complete_trial_loss_report_manifest.json").resolve()),
        "elapsed_s": meta["elapsed_s"],
    }
