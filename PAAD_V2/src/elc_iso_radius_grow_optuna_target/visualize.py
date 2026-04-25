"""Plotly / Optuna visualization bundle for IsoRadiusGrow target-driven studies.

All outputs go under::

    <run_root>/Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target/<experiment_name>/
        Visualizations_Optuna/<viz_bundle>/

so they never mix with ``Study/``, ``Trial_Models/``, or NucleusCell renders
(``Visualizations_NucleusCell/``).

The study is always loaded from ``Study/optuna_study.db`` (authoritative). A
snapshot table ``trials_from_database.{csv,parquet}`` is written into the same
``viz_bundle`` folder for archival alongside the HTML figures.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import optuna
import pandas as pd
import plotly.express as px

from ..elc_iso_radius_grow_optuna.io import ensure_elc_iso_radius_grow_optuna_dirs, resolve_run_root


def _vcfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return dict((cfg.get("elc_iso_radius_grow_optuna_target") or {}).get("visualization") or {})


def _plotlyjs_mode(cfg: Dict[str, Any]) -> str:
    return str(_vcfg(cfg).get("include_plotlyjs", "cdn"))


def _png_export_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    vc = _vcfg(cfg)
    return {
        "export_png": bool(vc.get("export_png", False)),
        "width": int(vc.get("png_width", 1600)),
        "height": int(vc.get("png_height", 1000)),
        "scale": float(vc.get("png_scale", 1.0)),
    }


def _write_html_and_png(
    fig: Any,
    html_path: Path,
    *,
    include_plotlyjs: str,
    png_cfg: Dict[str, Any],
    failures: List[Dict[str, str]],
) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(html_path), include_plotlyjs=include_plotlyjs, full_html=True)
    if not bool(png_cfg.get("export_png")):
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
        failures.append({"figure": html_path.name, "error": f"png_export_failed: {e}"})


def _sanitize_bundle(s: str | None) -> str:
    raw = (s or "").strip()
    if not raw:
        raw = time.strftime("bundle_%Y%m%d_%H%M%S")
    raw = re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw).strip("._-") or "bundle"
    return raw[:128]


def _load_study(dirs: Any, cfg: Dict[str, Any]) -> optuna.Study:
    ocfg = cfg.get("elc_iso_radius_grow_optuna_target") or {}
    summary_path = dirs.meta / "optuna_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        study_name = str(summary.get("study_name", ocfg.get("study_name", "")))
    else:
        study_name = str(ocfg.get("study_name", ""))
    if not study_name:
        raise RuntimeError(
            "missing study_name: set elc_iso_radius_grow_optuna_target.study_name in YAML "
            "or finish a run so Meta/optuna_summary.json exists"
        )
    db = dirs.study / "optuna_study.db"
    if not db.is_file():
        raise FileNotFoundError(f"optuna DB not found: {db}")
    storage = f"sqlite:///{db.resolve().as_posix()}"
    return optuna.load_study(study_name=study_name, storage=storage)


def _write_builtin_figures(
    study: optuna.Study,
    out_dir: Path,
    *,
    include_plotlyjs: str,
    png_cfg: Dict[str, Any],
    logger: Any,
) -> List[Dict[str, str]]:
    failures: List[Dict[str, str]] = []
    specs: List[tuple[str, Any]] = [
        ("optimization_history.html", lambda: optuna.visualization.plot_optimization_history(study)),
        ("param_importances.html", lambda: optuna.visualization.plot_param_importances(study)),
        ("parallel_coordinate.html", lambda: optuna.visualization.plot_parallel_coordinate(study)),
        ("slice.html", lambda: optuna.visualization.plot_slice(study)),
        ("edf.html", lambda: optuna.visualization.plot_edf(study)),
    ]
    # Only if at least one trial reported intermediate values
    try:
        if any(len(t.intermediate_values) > 0 for t in study.trials):
            specs.append(
                ("intermediate_values.html", lambda: optuna.visualization.plot_intermediate_values(study))
            )
    except Exception:
        pass

    for name, fn in specs:
        try:
            fig = fn()
            _write_html_and_png(fig, out_dir / name, include_plotlyjs=include_plotlyjs, png_cfg=png_cfg, failures=failures)
        except Exception as e:
            failures.append({"figure": name, "error": str(e)})
            logger.warning("optuna-target visualize figure failed %s: %s", name, str(e))
    return failures


def _write_trials_scatter(trials_df: pd.DataFrame, out_dir: Path, *, include_plotlyjs: str, png_cfg: Dict[str, Any], failures: List[Dict[str, str]]) -> None:
    if trials_df.empty or "number" not in trials_df.columns:
        return
    col_val = "value" if "value" in trials_df.columns else None
    if col_val is None:
        return
    use = trials_df.copy()
    use["_trial"] = use["number"]
    fig = px.scatter(
        use,
        x="_trial",
        y=col_val,
        color="state" if "state" in use.columns else None,
        title="Trial objective (from SQLite export)",
        labels={"_trial": "trial_number", col_val: "objective_value"},
    )
    _write_html_and_png(fig, out_dir / "objective_vs_trial_number.html", include_plotlyjs=include_plotlyjs, png_cfg=png_cfg, failures=failures)


def _write_index(out_dir: Path, meta: Dict[str, Any], html_files: List[str]) -> None:
    items = sorted([f for f in html_files if f != "index.html"])
    lis = "\n".join(f'<li><a href="{h}">{h}</a></li>' for h in items)
    body = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Optuna visualizations</title></head>
<body>
<h1>Optuna visualizations</h1>
<p>Bundle: <code>{meta.get("viz_bundle", "")}</code></p>
<ul>
{lis}
<li><a href="trials_from_database.csv">trials_from_database.csv</a> (authoritative snapshot)</li>
</ul>
<h2>Manifest</h2>
<pre>{json.dumps(meta, indent=2, ensure_ascii=False)}</pre>
</body></html>"""
    (out_dir / "index.html").write_text(body, encoding="utf-8")


def run_visualize_optuna_elc_iso_radius_grow_target(
    cfg: Dict[str, Any],
    run_id: str,
    experiment_name: str,
    viz_bundle: str | None,
    logger: Any,
) -> Dict[str, Any]:
    """Render standard Optuna Plotly figures + DB trial table under ``Visualizations_Optuna/<bundle>/``."""
    t0 = time.perf_counter()
    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_elc_iso_radius_grow_optuna_dirs(run_root, experiment_name=experiment_name)
    bundle = _sanitize_bundle(viz_bundle)
    out_dir = dirs.root / "Visualizations_Optuna" / bundle
    out_dir.mkdir(parents=True, exist_ok=True)

    study = _load_study(dirs, cfg)
    include_plotlyjs = _plotlyjs_mode(cfg)
    png_cfg = _png_export_cfg(cfg)
    failures: List[Dict[str, str]] = []

    trials_df = study.trials_dataframe(attrs=("number", "value", "params", "state", "user_attrs"))
    trials_df.to_csv(out_dir / "trials_from_database.csv", index=False)
    try:
        trials_df.to_parquet(out_dir / "trials_from_database.parquet", index=False)
    except Exception as e:
        failures.append({"figure": "trials_from_database.parquet", "error": str(e)})
        logger.warning("optuna-target visualize parquet export skipped: %s", str(e))

    failures.extend(_write_builtin_figures(study, out_dir, include_plotlyjs=include_plotlyjs, png_cfg=png_cfg, logger=logger))
    _write_trials_scatter(trials_df, out_dir, include_plotlyjs=include_plotlyjs, png_cfg=png_cfg, failures=failures)

    best_num = -1
    best_val: Any = None
    try:
        bt = study.best_trial
        best_num = int(bt.number)
        best_val = float(bt.value) if bt.value is not None else None
    except ValueError:
        pass

    meta = {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "viz_bundle": bundle,
        "study_name": getattr(study, "study_name", None) or (cfg.get("elc_iso_radius_grow_optuna_target") or {}).get("study_name"),
        "n_trials": int(len(study.trials)),
        "best_trial_number": best_num,
        "best_value": best_val,
        "database_path": str((dirs.study / "optuna_study.db").resolve()),
        "output_dir": str(out_dir.resolve()),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "visualize_manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    fail_df = pd.DataFrame(failures)
    fail_df.to_csv(out_dir / "visualize_failures.csv", index=False)

    html_files = [p.name for p in out_dir.glob("*.html")]
    _write_index(out_dir, meta, html_files)

    logger.info(
        "optuna-target visualize done exp=%s bundle=%s trials=%d best=%s out=%s",
        experiment_name,
        bundle,
        len(study.trials),
        best_val,
        str(out_dir),
    )
    return {
        "run_id": run_id,
        "experiment_name": experiment_name,
        "viz_bundle": bundle,
        "visualizations_dir": str(out_dir.resolve()),
        "trials_csv": str((out_dir / "trials_from_database.csv").resolve()),
        "manifest_json": str((out_dir / "visualize_manifest.json").resolve()),
        "failures_csv": str((out_dir / "visualize_failures.csv").resolve()),
        "best_trial_number": best_num,
        "best_value": best_val,
        "elapsed_s": meta["elapsed_s"],
    }
