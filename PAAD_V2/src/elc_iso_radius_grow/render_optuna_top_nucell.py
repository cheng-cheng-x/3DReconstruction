from __future__ import annotations

import copy
import html
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from .io import ensure_elc_iso_radius_grow_dirs, resolve_run_root
from .predict import run_predict_elc_iso_radius_grow
from .visualize_nuccell import run_visualize_elc_iso_radius_grow_3d_nucell


def _sort_top_ckpts(paths: List[Path]) -> List[Path]:
    def key(p: Path) -> Tuple[int, str]:
        m = re.search(r"rank_(\d+)", p.name, flags=re.IGNORECASE)
        return (int(m.group(1)) if m else 10**9, p.name)

    return sorted(paths, key=key)


def _symlink_elc_data(*, base_run_root: Path, sub_run_root: Path) -> None:
    src = base_run_root / "Ellipsoid_Layer_Continuation_IsoRadiusGrow" / "Data"
    if not src.exists():
        raise FileNotFoundError(f"base Data missing: {src}")
    dst_parent = sub_run_root / "Ellipsoid_Layer_Continuation_IsoRadiusGrow"
    dst_parent.mkdir(parents=True, exist_ok=True)
    dst = dst_parent / "Data"
    if dst.is_symlink() or dst.exists():
        if dst.is_dir() and not dst.is_symlink():
            raise RuntimeError(f"refuse to replace real directory with symlink: {dst}")
        dst.unlink()
    rel = os.path.relpath(src, start=dst_parent)
    dst.symlink_to(rel, target_is_directory=True)


def _cfg_for_ckpt_predict(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    if "cfg" not in ckpt:
        raise KeyError("checkpoint missing 'cfg' (expected Optuna trial export)")
    cfg = copy.deepcopy(ckpt["cfg"])
    z = cfg.setdefault("elc_iso_radius_grow", {})
    pred = z.setdefault("predict", {})
    pred["only_smoke_patches"] = True
    return cfg


def _per_model_folder_name(ckpt_stem: str) -> str:
    s = re.sub(r"[^0-9A-Za-z_.-]+", "_", ckpt_stem)
    return (s.strip("_")[:160] or "ckpt")


def _sub_run_id_under_output_root(*, model_run_root: Path, trial_cfg: Dict[str, Any]) -> str:
    cancer = str(trial_cfg["cancer_type"]).upper()
    out_root_trial = Path(str(trial_cfg["output_root"])) / cancer
    try:
        return str(model_run_root.resolve().relative_to(out_root_trial.resolve())).replace("\\", "/")
    except ValueError as e:
        raise RuntimeError(
            "render bundle must live under output_root/cancer_type "
            f"(got model_run_root={model_run_root} out_root={out_root_trial})"
        ) from e


def run_render_optuna_top_models_nucell_gallery(
    *,
    cfg: Dict[str, Any],
    base_run_id: str,
    top_models_dir: Path,
    limit_per_model: int,
    logger: logging.Logger,
    bundle_dir_name: str = "nucell_top_models_bundle",
) -> Dict[str, Any]:
    """Predict (smoke patches only) + Nucell viz for each Top_Models checkpoint; write one combined HTML.

    All per-model run trees and the gallery HTML live under
    ``<Top_Models.parent>/<bundle_dir_name>/`` (next to ``Top_Models``), so Optuna experiment
    outputs stay grouped instead of scattering new run dirs under ``output_root/cancer`` root.
    """
    base_run_root = resolve_run_root(cfg, base_run_id)
    top_models_dir = top_models_dir.resolve()
    if not top_models_dir.is_dir():
        raise FileNotFoundError(f"Top_Models directory not found: {top_models_dir}")
    ckpts = [p for p in top_models_dir.glob("rank_*.pt") if p.is_file()]
    if not ckpts:
        raise FileNotFoundError(f"no rank_*.pt under {top_models_dir}")
    ckpts = _sort_top_ckpts(ckpts)

    exp_root = top_models_dir.parent
    _bundle_name = str(bundle_dir_name).strip() or "nucell_top_models_bundle"
    bundle_dir = (exp_root / _bundle_name).resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    gallery_path = bundle_dir / "nucell_top_models_gallery.html"
    gallery_dir = bundle_dir

    sections: List[str] = []
    t0 = time.perf_counter()

    for ckpt_path in ckpts:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        trial_cfg = _cfg_for_ckpt_predict(ckpt)
        folder_name = _per_model_folder_name(ckpt_path.stem)
        sub_root = (bundle_dir / folder_name).resolve()
        sub_root.mkdir(parents=True, exist_ok=True)
        sub_run_id = _sub_run_id_under_output_root(model_run_root=sub_root, trial_cfg=trial_cfg)
        _symlink_elc_data(base_run_root=base_run_root, sub_run_root=sub_root)
        ensure_elc_iso_radius_grow_dirs(sub_root)
        (sub_root / "Logs").mkdir(parents=True, exist_ok=True)

        tn = ckpt.get("trial_number", "")
        obj = ckpt.get("objective_value", "")
        title = f"{ckpt_path.name}  trial={tn}  objective={obj}"
        logger.info("topnucell start sub_run_id=%s ckpt=%s", sub_run_id, ckpt_path)

        run_predict_elc_iso_radius_grow(
            cfg=trial_cfg, run_id=sub_run_id, ckpt_path=str(ckpt_path), logger=logger
        )
        run_visualize_elc_iso_radius_grow_3d_nucell(
            cfg=trial_cfg, run_id=sub_run_id, limit=int(limit_per_model), logger=logger
        )

        inner_index = sub_root / "Ellipsoid_Layer_Continuation_IsoRadiusGrow" / "Visualizations_NucleusCell" / "index.html"
        if not inner_index.exists():
            raise FileNotFoundError(f"missing viz index after render: {inner_index}")
        rel = os.path.relpath(inner_index, start=gallery_dir).replace(os.sep, "/")
        esc = html.escape(title)
        sections.append(
            f"<section class='block'><h2>{esc}</h2>"
            f"<p><a href='{html.escape(rel)}' target='_blank' rel='noopener'>open tab</a></p>"
            f"<iframe class='frame' src='{html.escape(rel)}' title='{esc}' loading='lazy'></iframe></section>"
        )
        logger.info("topnucell done sub_run_id=%s", sub_run_id)

    body = "\n".join(sections)
    gallery_path.write_text(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(base_run_id)} Optuna Top Models — NucleusCell</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 16px; background: #fafafa; }}
h1 {{ font-size: 1.25rem; }}
section.block {{ margin-bottom: 48px; border: 1px solid #ddd; border-radius: 8px; padding: 12px; background: #fff; }}
iframe.frame {{ width: 100%; height: 920px; border: 1px solid #ccc; border-radius: 6px; }}
a {{ color: #06c; }}
</style></head><body>
<h1>Optuna Top Models — NucleusCell (limit={int(limit_per_model)} per model)</h1>
<p>Base run: <code>{html.escape(base_run_id)}</code> · Top_Models: <code>{html.escape(str(top_models_dir))}</code></p>
<p>Bundle dir: <code>{html.escape(str(bundle_dir))}</code></p>
{body}
</body></html>""",
        encoding="utf-8",
    )

    elapsed = round(time.perf_counter() - t0, 3)
    logger.info("nucell_top_models_gallery written %s elapsed_s=%s", str(gallery_path), elapsed)
    return {
        "base_run_id": base_run_id,
        "top_models_dir": str(top_models_dir),
        "render_bundle_dir": str(bundle_dir),
        "gallery_html": str(gallery_path),
        "n_models": int(len(ckpts)),
        "limit_per_model": int(limit_per_model),
        "elapsed_s": elapsed,
    }


def run_visualize_optuna_elc_iso_trial_nucell(
    *,
    cfg: Dict[str, Any],
    base_run_id: str,
    ckpt_path: Path,
    experiment_name: str,
    viz_subdir: str | None,
    limit: int,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Predict (smoke) + NucleusCell viz for one Optuna trial checkpoint.

    Writes under::

        <run_root>/Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target/<experiment>/
            Visualizations_NucleusCell/<viz_subdir>/

    so Optuna artefacts stay grouped; each ``viz_subdir`` is an isolated mini run tree
    (symlinked ``Data``, ``Predictions``, ``Visualizations_NucleusCell``, …).
    """
    base_run_root = resolve_run_root(cfg, base_run_id)
    ckpt_path = ckpt_path.expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    exp = str(experiment_name or "").strip() or "sval_target_huber"
    folder_name = str(viz_subdir).strip() if viz_subdir else _per_model_folder_name(ckpt_path.stem)
    if not folder_name:
        folder_name = "trial_ckpt"

    exp_root = base_run_root / "Ellipsoid_Layer_Continuation_IsoRadiusGrow_Optuna_Target" / exp
    sub_root = (exp_root / "Visualizations_NucleusCell" / folder_name).resolve()
    sub_root.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    trial_cfg = _cfg_for_ckpt_predict(ckpt)
    sub_run_id = _sub_run_id_under_output_root(model_run_root=sub_root, trial_cfg=trial_cfg)

    manifest = {
        "base_run_id": base_run_id,
        "optuna_experiment": exp,
        "ckpt_path": str(ckpt_path),
        "viz_subdir": folder_name,
        "sub_run_id": sub_run_id,
        "trial_number": ckpt.get("trial_number"),
        "objective_value": ckpt.get("objective_value"),
        "limit": int(limit),
    }
    (sub_root / "viz_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    logger.info("optuna-trial-nucell sub_root=%s ckpt=%s", str(sub_root), str(ckpt_path))
    _symlink_elc_data(base_run_root=base_run_root, sub_run_root=sub_root)
    ensure_elc_iso_radius_grow_dirs(sub_root)
    (sub_root / "Logs").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    run_predict_elc_iso_radius_grow(
        cfg=trial_cfg, run_id=sub_run_id, ckpt_path=str(ckpt_path), logger=logger
    )
    viz_out = run_visualize_elc_iso_radius_grow_3d_nucell(
        cfg=trial_cfg, run_id=sub_run_id, limit=int(limit), logger=logger
    )
    elapsed = round(time.perf_counter() - t0, 3)
    manifest["elapsed_s"] = elapsed
    manifest["visualizations_dir"] = viz_out.get("visualizations_dir")
    (sub_root / "viz_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("optuna-trial-nucell done elapsed_s=%s index=%s", elapsed, viz_out.get("visualizations_dir"))
    return {
        "base_run_id": base_run_id,
        "ckpt_path": str(ckpt_path),
        "sub_root": str(sub_root),
        "sub_run_id": sub_run_id,
        **viz_out,
        "elapsed_s": elapsed,
    }
