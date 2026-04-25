from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from ..io.manifest_io import write_manifest_csv, write_source_summary_csv


def _build_tissue_mask(image_rgb: np.ndarray, white_cutoff: int = 220) -> np.ndarray:
    is_white = np.all(image_rgb >= white_cutoff, axis=2)
    tissue = ~is_white
    return tissue.astype(bool)


def _estimate_patch_tissue_ratio(
    tissue_mask_thumb: np.ndarray,
    left: int,
    top: int,
    patch_size: int,
    full_w: int,
    full_h: int,
) -> float:
    h_t, w_t = tissue_mask_thumb.shape
    x0 = int(np.floor(left / max(full_w, 1) * w_t))
    x1 = int(np.ceil((left + patch_size) / max(full_w, 1) * w_t))
    y0 = int(np.floor(top / max(full_h, 1) * h_t))
    y1 = int(np.ceil((top + patch_size) / max(full_h, 1) * h_t))
    x0 = int(np.clip(x0, 0, w_t - 1))
    x1 = int(np.clip(x1, x0 + 1, w_t))
    y0 = int(np.clip(y0, 0, h_t - 1))
    y1 = int(np.clip(y1, y0 + 1, h_t))
    region = tissue_mask_thumb[y0:y1, x0:x1]
    return float(region.mean()) if region.size > 0 else 0.0


def _assign_split(rows: List[Dict[str, Any]], seed: int, train_ratio: float) -> None:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    n_train = int(round(len(rows) * train_ratio))
    train_set = set(idx[:n_train].tolist())
    for i, row in enumerate(rows):
        row["split"] = "train" if i in train_set else "val"


def patchify_svs(cfg: Dict[str, Any], logger) -> Dict[str, Any]:
    import openslide  # type: ignore

    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)

    cancer_type = str(cfg["cancer_type"]).upper()
    patchify_cfg = cfg["patchify"]
    source_dir = Path(str(patchify_cfg["source_dir"]))
    out_root = Path(str(patchify_cfg["output_root"]))
    patch_size = int(patchify_cfg.get("patch_size", 1000))
    n_per_slide = int(patchify_cfg.get("n_per_slide", 20))
    target_slides = int(patchify_cfg.get("target_slides", 0))
    tissue_threshold = float(patchify_cfg.get("tissue_threshold", 0.6))
    white_threshold = float(patchify_cfg.get("white_threshold", 0.35))
    thumb_max_side = int(patchify_cfg.get("thumbnail_max_side", 2048))
    max_trials_per_slide = int(patchify_cfg.get("max_trials_per_slide", max(n_per_slide * 30, 600)))
    svs_level = int(patchify_cfg.get("svs_level", 0))
    split_ratio_train = float(patchify_cfg.get("split_ratio_train", 0.8))

    images_dir = out_root / "images"
    meta_dir = out_root / "meta"
    logs_dir = out_root / "logs"
    images_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    source_files = sorted(source_dir.glob("*.svs"))
    if not source_files:
        raise RuntimeError(f"No SVS files found under: {source_dir}")

    if target_slides <= 0:
        target_slides = len(source_files)

    rng.shuffle(source_files)
    source_files = source_files[:target_slides]

    logger.info(
        "patchify start cancer=%s source=%s slides=%d patch_size=%d n_per_slide=%d seed=%d",
        cancer_type,
        source_dir,
        len(source_files),
        patch_size,
        n_per_slide,
        seed,
    )

    manifest_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for src in source_files:
        selected_this_slide = 0
        candidates_this_slide = 0
        used_coords = set()
        try:
            slide = openslide.OpenSlide(str(src))
            try:
                full_w, full_h = slide.dimensions
                if full_w < patch_size or full_h < patch_size:
                    summary_rows.append(
                        {
                            "source_image": src.name,
                            "n_patches_selected": 0,
                            "n_candidates": 0,
                            "tissue_coverage_est": 0.0,
                            "read_level": svs_level,
                        }
                    )
                    continue

                thumb = slide.get_thumbnail((thumb_max_side, thumb_max_side)).convert("RGB")
                tissue_mask = _build_tissue_mask(np.asarray(thumb), white_cutoff=220)
                tissue_coverage_est = float(tissue_mask.mean())

                for _ in range(max_trials_per_slide):
                    if selected_this_slide >= n_per_slide:
                        break
                    max_x = full_w - patch_size
                    max_y = full_h - patch_size
                    left = int(rng.integers(0, max_x + 1))
                    top = int(rng.integers(0, max_y + 1))
                    key = (left, top)
                    if key in used_coords:
                        continue
                    used_coords.add(key)
                    candidates_this_slide += 1

                    tissue_ratio_thumb = _estimate_patch_tissue_ratio(
                        tissue_mask,
                        left=left,
                        top=top,
                        patch_size=patch_size,
                        full_w=full_w,
                        full_h=full_h,
                    )
                    if tissue_ratio_thumb < tissue_threshold:
                        continue

                    patch = slide.read_region((left, top), svs_level, (patch_size, patch_size)).convert("RGB")
                    patch_arr = np.asarray(patch)
                    white_ratio = float(np.all(patch_arr > 220, axis=2).mean())
                    tissue_ratio = float(1.0 - white_ratio)
                    if white_ratio > white_threshold or tissue_ratio < tissue_threshold:
                        continue

                    patch_id = f"{src.stem}__x{left}__y{top}__sz{patch_size}__L{svs_level}"
                    patch_path = images_dir / f"{patch_id}.png"
                    patch.save(patch_path)

                    manifest_rows.append(
                        {
                            "patch_id": patch_id,
                            "cancer_type": cancer_type,
                            "source_image": src.name,
                            "image_path": str(patch_path),
                            "width": patch_size,
                            "height": patch_size,
                            "left": left,
                            "top": top,
                            "patch_size": patch_size,
                            "tissue_ratio": round(tissue_ratio, 6),
                            "split": "train",
                            "seed": seed,
                            "svs_level": svs_level,
                        }
                    )
                    selected_this_slide += 1

                summary_rows.append(
                    {
                        "source_image": src.name,
                        "n_patches_selected": selected_this_slide,
                        "n_candidates": candidates_this_slide,
                        "tissue_coverage_est": round(tissue_coverage_est, 6),
                        "read_level": svs_level,
                    }
                )
                logger.info(
                    "slide=%s selected=%d/%d candidates=%d total_patches=%d",
                    src.name,
                    selected_this_slide,
                    n_per_slide,
                    candidates_this_slide,
                    len(manifest_rows),
                )
            finally:
                slide.close()
        except Exception:
            logger.exception("patchify failed on slide=%s", src.name)

    _assign_split(manifest_rows, seed=seed, train_ratio=split_ratio_train)

    manifest_path = meta_dir / "patch_manifest.csv"
    summary_path = meta_dir / "source_summary.csv"
    write_manifest_csv(manifest_rows, manifest_path)
    write_source_summary_csv(summary_rows, summary_path)

    # Reproducibility artifact for selected patches.
    selected_path = meta_dir / "selected_patch_ids.csv"
    import pandas as pd

    pd.DataFrame(
        [{"order": i + 1, "patch_id": r["patch_id"], "seed": seed} for i, r in enumerate(manifest_rows)],
        columns=["order", "patch_id", "seed"],
    ).to_csv(selected_path, index=False)

    return {
        "manifest_path": str(manifest_path),
        "summary_path": str(summary_path),
        "selected_patch_ids": str(selected_path),
        "n_patches": len(manifest_rows),
        "n_slides": len(source_files),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
