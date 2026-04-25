from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

from ..io.manifest_io import write_manifest_csv, write_source_summary_csv


_WORKER_SLIDE = None
_WORKER_PATCH_SIZE = 1000
_WORKER_SVS_LEVEL = 0
_WORKER_WHITE_THRESHOLD = 0.35
_WORKER_TISSUE_THRESHOLD = 0.6
_WORKER_IMAGES_DIR = ""
_WORKER_SRC_STEM = ""


def _init_grid_worker(
    slide_path: str,
    patch_size: int,
    svs_level: int,
    white_threshold: float,
    tissue_threshold: float,
    images_dir: str,
) -> None:
    import openslide  # type: ignore

    global _WORKER_SLIDE, _WORKER_PATCH_SIZE, _WORKER_SVS_LEVEL
    global _WORKER_WHITE_THRESHOLD, _WORKER_TISSUE_THRESHOLD, _WORKER_IMAGES_DIR, _WORKER_SRC_STEM
    _WORKER_SLIDE = openslide.OpenSlide(slide_path)
    _WORKER_PATCH_SIZE = patch_size
    _WORKER_SVS_LEVEL = svs_level
    _WORKER_WHITE_THRESHOLD = white_threshold
    _WORKER_TISSUE_THRESHOLD = tissue_threshold
    _WORKER_IMAGES_DIR = images_dir
    _WORKER_SRC_STEM = Path(slide_path).stem


def _close_worker_slide() -> None:
    global _WORKER_SLIDE
    if _WORKER_SLIDE is not None:
        _WORKER_SLIDE.close()
        _WORKER_SLIDE = None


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


def _filter_source_files(source_files: List[Path], slide_filter: Dict[str, Any]) -> List[Path]:
    sample_type_in = [str(x) for x in slide_filter.get("sample_type_in", [])]
    dx_in = [str(x) for x in slide_filter.get("dx_in", [])]
    if not sample_type_in and not dx_in:
        return source_files

    out: List[Path] = []
    for p in source_files:
        name = p.name
        sample_ok = True
        dx_ok = True
        if sample_type_in:
            m = re.search(r"-(\d\d)Z-", name)
            sample = m.group(1) if m else ""
            sample_ok = sample in sample_type_in
        if dx_in:
            m = re.search(r"-DX(\d+)\.svs$", name, flags=re.IGNORECASE)
            dx = m.group(1) if m else ""
            dx_ok = dx in dx_in
        if sample_ok and dx_ok:
            out.append(p)
    return out


def _chunked(seq: Sequence[Tuple[int, int, int]], chunk_size: int) -> List[List[Tuple[int, int, int]]]:
    if chunk_size <= 0:
        chunk_size = 32
    return [list(seq[i : i + chunk_size]) for i in range(0, len(seq), chunk_size)]


def _process_grid_chunk(coords: List[Tuple[int, int, int]]) -> Dict[str, Any]:
    if _WORKER_SLIDE is None:
        raise RuntimeError("worker slide is not initialized")

    out: List[Dict[str, Any]] = []
    read_s = 0.0
    qc_s = 0.0
    save_s = 0.0
    src_stem = _WORKER_SRC_STEM or "slide"

    for idx, left, top in coords:
        try:
            t0 = time.perf_counter()
            patch = _WORKER_SLIDE.read_region((left, top), _WORKER_SVS_LEVEL, (_WORKER_PATCH_SIZE, _WORKER_PATCH_SIZE))
            read_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            patch_arr = np.asarray(patch)
            if patch_arr.ndim == 3 and patch_arr.shape[2] >= 3:
                rgb_arr = patch_arr[:, :, :3]
            else:
                rgb_arr = patch_arr
            white_ratio = float(np.all(rgb_arr > 220, axis=2).mean())
            tissue_ratio = float(1.0 - white_ratio)
            qc_s += time.perf_counter() - t0

            if white_ratio > _WORKER_WHITE_THRESHOLD or tissue_ratio < _WORKER_TISSUE_THRESHOLD:
                out.append(
                    {
                        "index": idx,
                        "left": left,
                        "top": top,
                        "status": "reject_qc",
                        "tissue_ratio": tissue_ratio,
                        "white_ratio": white_ratio,
                        "error": "",
                    }
                )
                continue

            patch_id = f"{src_stem}__x{left}__y{top}__sz{_WORKER_PATCH_SIZE}__L{_WORKER_SVS_LEVEL}"
            patch_path = str(Path(_WORKER_IMAGES_DIR) / f"{patch_id}.png")
            t0 = time.perf_counter()
            patch.convert("RGB").save(patch_path)
            save_s += time.perf_counter() - t0

            out.append(
                {
                    "index": idx,
                    "left": left,
                    "top": top,
                    "status": "ok",
                    "patch_id": patch_id,
                    "image_path": patch_path,
                    "tissue_ratio": tissue_ratio,
                    "white_ratio": white_ratio,
                    "error": "",
                }
            )
        except Exception as e:
            out.append(
                {
                    "index": idx,
                    "left": left,
                    "top": top,
                    "status": "worker_error",
                    "tissue_ratio": 0.0,
                    "white_ratio": 0.0,
                    "error": str(e),
                }
            )

    return {
        "rows": out,
        "timing": {
            "read_s": read_s,
            "qc_s": qc_s,
            "save_s": save_s,
            "n_coords": len(coords),
        },
    }


def patchify_svs(cfg: Dict[str, Any], logger) -> Dict[str, Any]:
    import openslide  # type: ignore
    import pandas as pd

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
    sampling_cfg = patchify_cfg.get("sampling", {})
    sampling_mode = str(sampling_cfg.get("mode", "random")).strip().lower()
    slide_filter = patchify_cfg.get("slide_filter", {})

    parallel_cfg = patchify_cfg.get("parallel", {})
    parallel_enabled = bool(parallel_cfg.get("enabled", True))
    num_workers = max(1, int(parallel_cfg.get("num_workers", 8)))
    chunk_size = max(1, int(parallel_cfg.get("chunk_size", 128)))

    qc_cfg = patchify_cfg.get("qc", {})
    thumbnail_prescreen = bool(qc_cfg.get("thumbnail_prescreen", False))

    images_dir = out_root / "images"
    meta_dir = out_root / "meta"
    logs_dir = out_root / "logs"
    images_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    source_files = sorted(source_dir.glob("*.svs"))
    if not source_files:
        raise RuntimeError(f"No SVS files found under: {source_dir}")

    source_files = _filter_source_files(source_files, slide_filter)
    if not source_files:
        raise RuntimeError(f"No SVS files after slide_filter under: {source_dir}")

    if target_slides <= 0:
        target_slides = len(source_files)

    if sampling_mode != "grid_nonoverlap":
        rng.shuffle(source_files)
    source_files = source_files[:target_slides]

    logger.info(
        "patchify start cancer=%s source=%s slides=%d patch_size=%d sampling_mode=%s n_per_slide=%d seed=%d parallel_enabled=%s num_workers=%d chunk_size=%d thumbnail_prescreen=%s",
        cancer_type,
        source_dir,
        len(source_files),
        patch_size,
        sampling_mode,
        n_per_slide,
        seed,
        parallel_enabled,
        num_workers,
        chunk_size,
        thumbnail_prescreen,
    )

    manifest_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []

    for src in source_files:
        selected_this_slide = 0
        candidates_this_slide = 0
        used_coords = set()
        n_grid_total = 0
        n_grid_pass_qc = 0
        n_grid_reject_qc = 0
        n_worker_failures = 0
        timing_read_s = 0.0
        timing_qc_s = 0.0
        timing_save_s = 0.0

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
                            "n_grid_total": 0,
                            "n_grid_pass_qc": 0,
                            "n_grid_reject_qc": 0,
                            "n_worker_failures": 0,
                        }
                    )
                    continue

                thumb = slide.get_thumbnail((thumb_max_side, thumb_max_side)).convert("RGB")
                tissue_mask = _build_tissue_mask(np.asarray(thumb), white_cutoff=220)
                tissue_coverage_est = float(tissue_mask.mean())
            finally:
                slide.close()

            if sampling_mode == "grid_nonoverlap":
                max_x = full_w - patch_size
                max_y = full_h - patch_size
                coords: List[Tuple[int, int, int]] = []
                idx = 0
                for top in range(0, max_y + 1, patch_size):
                    for left in range(0, max_x + 1, patch_size):
                        coords.append((idx, left, top))
                        idx += 1
                n_grid_total = len(coords)

                if thumbnail_prescreen:
                    coords_prescreen: List[Tuple[int, int, int]] = []
                    for item in coords:
                        i, left, top = item
                        tissue_ratio_thumb = _estimate_patch_tissue_ratio(
                            tissue_mask,
                            left=left,
                            top=top,
                            patch_size=patch_size,
                            full_w=full_w,
                            full_h=full_h,
                        )
                        if tissue_ratio_thumb < tissue_threshold:
                            n_grid_reject_qc += 1
                        else:
                            coords_prescreen.append(item)
                    coords = coords_prescreen

                candidates_this_slide = len(coords)
                results: List[Dict[str, Any]] = []

                if parallel_enabled and num_workers > 1 and coords:
                    chunks = _chunked(coords, chunk_size)
                    with ProcessPoolExecutor(
                        max_workers=num_workers,
                        initializer=_init_grid_worker,
                        initargs=(
                            str(src),
                            patch_size,
                            svs_level,
                            white_threshold,
                            tissue_threshold,
                            str(images_dir),
                        ),
                    ) as ex:
                        futures = [
                            ex.submit(_process_grid_chunk, ch)
                            for ch in chunks
                        ]
                        for fut in as_completed(futures):
                            payload = fut.result()
                            results.extend(payload["rows"])
                            t = payload["timing"]
                            timing_read_s += float(t.get("read_s", 0.0))
                            timing_qc_s += float(t.get("qc_s", 0.0))
                            timing_save_s += float(t.get("save_s", 0.0))
                elif coords:
                    _init_grid_worker(
                        str(src),
                        patch_size,
                        svs_level,
                        white_threshold,
                        tissue_threshold,
                        str(images_dir),
                    )
                    try:
                        payload = _process_grid_chunk(coords)
                        results = payload["rows"]
                        t = payload["timing"]
                        timing_read_s += float(t.get("read_s", 0.0))
                        timing_qc_s += float(t.get("qc_s", 0.0))
                        timing_save_s += float(t.get("save_s", 0.0))
                    finally:
                        _close_worker_slide()

                results.sort(key=lambda x: int(x.get("index", 0)))
                for r in results:
                    status = str(r.get("status", "worker_error"))
                    if status == "ok":
                        manifest_rows.append(
                            {
                                "patch_id": str(r["patch_id"]),
                                "cancer_type": cancer_type,
                                "source_image": src.name,
                                "image_path": str(r["image_path"]),
                                "width": patch_size,
                                "height": patch_size,
                                "left": int(r["left"]),
                                "top": int(r["top"]),
                                "patch_size": patch_size,
                                "tissue_ratio": round(float(r["tissue_ratio"]), 6),
                                "split": "train",
                                "seed": seed,
                                "svs_level": svs_level,
                            }
                        )
                        selected_this_slide += 1
                        n_grid_pass_qc += 1
                    elif status == "reject_qc":
                        n_grid_reject_qc += 1
                    else:
                        n_worker_failures += 1
                        failure_rows.append(
                            {
                                "source_image": src.name,
                                "left": int(r.get("left", -1)),
                                "top": int(r.get("top", -1)),
                                "error": str(r.get("error", "worker_error")),
                            }
                        )
            else:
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

                    slide = openslide.OpenSlide(str(src))
                    try:
                        patch = slide.read_region((left, top), svs_level, (patch_size, patch_size)).convert("RGB")
                    finally:
                        slide.close()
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
                    "n_grid_total": n_grid_total,
                    "n_grid_pass_qc": n_grid_pass_qc,
                    "n_grid_reject_qc": n_grid_reject_qc,
                    "n_worker_failures": n_worker_failures,
                }
            )
            logger.info(
                "slide=%s selected=%d candidates=%d total_patches=%d grid_total=%d grid_pass_qc=%d grid_reject_qc=%d n_worker_failures=%d timing_read_s=%.3f timing_qc_s=%.3f timing_save_s=%.3f timing_total_s=%.3f",
                src.name,
                selected_this_slide,
                candidates_this_slide,
                len(manifest_rows),
                n_grid_total,
                n_grid_pass_qc,
                n_grid_reject_qc,
                n_worker_failures,
                timing_read_s,
                timing_qc_s,
                timing_save_s,
                timing_read_s + timing_qc_s + timing_save_s,
            )
        except Exception:
            logger.exception("patchify failed on slide=%s", src.name)

    _assign_split(manifest_rows, seed=seed, train_ratio=split_ratio_train)

    manifest_path = meta_dir / "patch_manifest.csv"
    summary_path = meta_dir / "source_summary.csv"
    failures_path = meta_dir / "patchify_failures.csv"

    write_manifest_csv(manifest_rows, manifest_path)
    write_source_summary_csv(summary_rows, summary_path)
    pd.DataFrame(failure_rows, columns=["source_image", "left", "top", "error"]).to_csv(failures_path, index=False)

    selected_path = meta_dir / "selected_patch_ids.csv"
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
