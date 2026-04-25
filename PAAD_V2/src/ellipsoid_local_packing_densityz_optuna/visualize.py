from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import optuna
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .io import ensure_ellipsoid_local_packing_densityz_optuna_dirs, resolve_run_root


def _plotlyjs_mode(cfg: Dict[str, Any]) -> str:
    vcfg = cfg.get("ellipsoid_local_packing_densityz_optuna", {}).get("visualization", {})
    return str(vcfg.get("include_plotlyjs", "cdn"))


def _builtin_only(cfg: Dict[str, Any]) -> bool:
    vcfg = cfg.get("ellipsoid_local_packing_densityz_optuna", {}).get("visualization", {})
    return bool(vcfg.get("builtin_only", True))


def _png_export_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    vcfg = cfg.get("ellipsoid_local_packing_densityz_optuna", {}).get("visualization", {})
    return {
        "export_png": bool(vcfg.get("export_png", True)),
        "width": int(vcfg.get("png_width", 1600)),
        "height": int(vcfg.get("png_height", 1000)),
        "scale": float(vcfg.get("png_scale", 1.0)),
    }


def _write_html_and_png(fig, html_path: Path, include_plotlyjs: str, png_cfg: Dict[str, Any], failures: List[Dict[str, str]]) -> None:
    fig.write_html(str(html_path), include_plotlyjs=include_plotlyjs, full_html=True)
    if not bool(png_cfg.get("export_png", True)):
        return
    png_path = html_path.with_suffix(".png")
    try:
        fig.write_image(
            str(png_path),
            width=int(png_cfg.get("width", 1600)),
            height=int(png_cfg.get("height", 1000)),
            scale=float(png_cfg.get("scale", 1.0)),
        )
    except Exception as e:
        failures.append({"figure": png_path.name, "error": f"png_export_failed: {e}"})


def _collect_experiments(run_root: Path, selected: str | None) -> List[str]:
    base = run_root / "Ellipsoid_Local_Packing_DensityZ_Optuna"
    if not base.exists():
        return []
    if selected:
        return [selected]
    out: List[str] = []
    for p in sorted([x for x in base.iterdir() if x.is_dir()], key=lambda x: x.name):
        if (p / "Study" / "optuna_study.db").exists():
            out.append(p.name)
    return out


def _load_study(dirs, fallback_name: str) -> optuna.Study:
    summary_path = dirs.meta / "optuna_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        study_name = str(summary.get("study_name", fallback_name))
    else:
        study_name = fallback_name
    storage = f"sqlite:///{dirs.study / 'optuna_study.db'}"
    return optuna.load_study(study_name=study_name, storage=storage)


def _write_optuna_figures(study: optuna.Study, out_dir: Path, include_plotlyjs: str, png_cfg: Dict[str, Any], logger) -> List[Dict[str, str]]:
    failures: List[Dict[str, str]] = []
    figures = [
        ("optimization_history.html", lambda: optuna.visualization.plot_optimization_history(study)),
        ("param_importances.html", lambda: optuna.visualization.plot_param_importances(study)),
        ("parallel_coordinate.html", lambda: optuna.visualization.plot_parallel_coordinate(study)),
        ("slice.html", lambda: optuna.visualization.plot_slice(study)),
        ("edf.html", lambda: optuna.visualization.plot_edf(study)),
    ]
    for name, fn in figures:
        try:
            fig = fn()
            _write_html_and_png(fig, out_dir / name, include_plotlyjs=include_plotlyjs, png_cfg=png_cfg, failures=failures)
        except Exception as e:
            failures.append({"figure": name, "error": str(e)})
            logger.warning("optuna fig failed %s: %s", name, str(e))
    return failures


def _write_diagnostic_figures(metrics_df: pd.DataFrame, out_dir: Path, include_plotlyjs: str, png_cfg: Dict[str, Any], failures: List[Dict[str, str]]) -> None:
    if metrics_df.empty:
        return
    use = metrics_df.sort_values("objective_j", ascending=True).copy()

    if {"objective_j", "flat_ratio", "mean_out_rate", "mean_contact_gap"}.issubset(use.columns):
        fig = px.scatter(
            use,
            x="flat_ratio",
            y="mean_out_rate",
            color="objective_j",
            size="mean_contact_gap",
            hover_data=["trial_number"],
            title="Diagnostics: Flat Ratio vs Out Rate",
        )
        _write_html_and_png(fig, out_dir / "diag_flat_vs_out.html", include_plotlyjs=include_plotlyjs, png_cfg=png_cfg, failures=failures)

    if {"trial_number", "objective_j"}.issubset(use.columns):
        fig = px.line(use.sort_values("trial_number"), x="trial_number", y="objective_j", title="Objective by Trial")
        _write_html_and_png(fig, out_dir / "objective_by_trial.html", include_plotlyjs=include_plotlyjs, png_cfg=png_cfg, failures=failures)

    cols = [
        "mean_out_rate",
        "p95_out_rate",
        "flat_ratio",
        "mean_aspect",
        "sep_violation_ratio",
        "too_far_ratio",
        "mean_patch_zvar",
    ]
    cols = [c for c in cols if c in use.columns]
    if cols:
        best = use.iloc[0]
        fig = go.Figure(
            data=go.Scatterpolar(
                r=[float(best[c]) for c in cols],
                theta=cols,
                fill="toself",
                name=f"trial_{int(best['trial_number'])}",
            )
        )
        fig.update_layout(title="Best Trial Diagnostic Radar")
        _write_html_and_png(fig, out_dir / "best_trial_radar.html", include_plotlyjs=include_plotlyjs, png_cfg=png_cfg, failures=failures)


def run_visualize_optuna_ellipsoid_local_packing_densityz(
    cfg: Dict[str, Any],
    run_id: str,
    experiment_name: str | None,
    logger,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    run_root = resolve_run_root(cfg, run_id)
    include_plotlyjs = _plotlyjs_mode(cfg)
    builtin_only = _builtin_only(cfg)
    png_cfg = _png_export_cfg(cfg)
    exp_names = _collect_experiments(run_root, selected=experiment_name)
    if not exp_names:
        raise RuntimeError(f"no optuna experiments found under {run_root / 'Ellipsoid_Local_Packing_DensityZ_Optuna'}")

    base = run_root / "Ellipsoid_Local_Packing_DensityZ_Optuna"
    compare_rows: List[Dict[str, Any]] = []
    all_fail_rows: List[Dict[str, Any]] = []

    for exp in exp_names:
        dirs = ensure_ellipsoid_local_packing_densityz_optuna_dirs(run_root, experiment_name=exp)
        study = _load_study(dirs, fallback_name=f"ellipsoid_local_packing_densityz_{exp}")
        vis_dir = dirs.visualizations
        vis_dir.mkdir(parents=True, exist_ok=True)

        exp_fail_rows: List[Dict[str, str]] = []
        fig_fail = _write_optuna_figures(
            study=study,
            out_dir=vis_dir,
            include_plotlyjs=include_plotlyjs,
            png_cfg=png_cfg,
            logger=logger,
        )
        exp_fail_rows.extend(fig_fail)

        metrics_csv = dirs.study / "optuna_trial_metrics.csv"
        if metrics_csv.exists():
            metrics_df = pd.read_csv(metrics_csv)
            if not builtin_only:
                _write_diagnostic_figures(
                    metrics_df,
                    vis_dir,
                    include_plotlyjs=include_plotlyjs,
                    png_cfg=png_cfg,
                    failures=exp_fail_rows,
                )
            if not metrics_df.empty:
                best = metrics_df.sort_values("objective_j", ascending=True).iloc[0].to_dict()
            else:
                best = {}
        else:
            metrics_df = pd.DataFrame()
            best = {}

        compare_rows.append(
            {
                "experiment_name": exp,
                "n_trials_total": int(len(study.trials)),
                "n_trials_complete": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)),
                "best_value": float(study.best_value) if len(study.trials) > 0 else float("nan"),
                "best_trial_number": int(study.best_trial.number) if len(study.trials) > 0 else -1,
                "best_objective_j_csv": float(best.get("objective_j", float("nan"))),
                "best_flat_ratio": float(best.get("flat_ratio", float("nan"))),
                "best_mean_out_rate": float(best.get("mean_out_rate", float("nan"))),
                "best_sep_violation_ratio": float(best.get("sep_violation_ratio", float("nan"))),
                "best_too_far_ratio": float(best.get("too_far_ratio", float("nan"))),
                "visualizations_dir": str(vis_dir),
            }
        )
        for r in exp_fail_rows:
            all_fail_rows.append({"experiment_name": exp, **r})
        logger.info("optuna visualize done exp=%s trials=%d best=%.6f", exp, len(study.trials), float(study.best_value))

    compare_dir = base / "_Compare"
    compare_dir.mkdir(parents=True, exist_ok=True)
    compare_df = pd.DataFrame(compare_rows).sort_values("best_value", ascending=True)
    compare_csv = compare_dir / "experiments_compare.csv"
    compare_df.to_csv(compare_csv, index=False)

    if not compare_df.empty:
        fig = px.bar(compare_df, x="experiment_name", y="best_value", title="Best Objective by Experiment")
        _write_html_and_png(
            fig,
            compare_dir / "best_objective_bar.html",
            include_plotlyjs=include_plotlyjs,
            png_cfg=png_cfg,
            failures=all_fail_rows,
        )
        fig2 = px.scatter(
            compare_df,
            x="best_flat_ratio",
            y="best_mean_out_rate",
            color="experiment_name",
            size="best_value",
            hover_data=["best_trial_number"],
            title="Experiment Compare: Flat Ratio vs Out Rate",
        )
        _write_html_and_png(
            fig2,
            compare_dir / "compare_flat_vs_out.html",
            include_plotlyjs=include_plotlyjs,
            png_cfg=png_cfg,
            failures=all_fail_rows,
        )

    fail_df = pd.DataFrame(all_fail_rows)
    fail_csv = compare_dir / "visualize_failures.csv"
    fail_df.to_csv(fail_csv, index=False)

    summary = {
        "run_id": run_id,
        "experiments": exp_names,
        "compare_csv": str(compare_csv),
        "failures_csv": str(fail_csv),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (compare_dir / "visualize_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
