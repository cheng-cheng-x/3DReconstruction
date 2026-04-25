from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


@dataclass
class GeometryVizDirs:
    root: Path
    tables: Path
    figures: Path
    triplets: Path
    meta: Path


def _ensure_dirs(run_root: Path) -> GeometryVizDirs:
    root = run_root / "Postprocess" / "CellposeGeometry"
    tables = root / "Tables"
    figures = root / "Figures"
    triplets = figures / "Triplets"
    meta = root / "Meta"
    for p in [root, tables, figures, triplets, meta]:
        p.mkdir(parents=True, exist_ok=True)
    return GeometryVizDirs(root=root, tables=tables, figures=figures, triplets=triplets, meta=meta)


def _resolve_run_root(output_root: Path, cancer: str, run_id: Optional[str]) -> Tuple[str, Path]:
    cancer_dir = output_root / cancer.upper()
    if not cancer_dir.exists():
        raise FileNotFoundError(f"cancer result dir not found: {cancer_dir}")

    if run_id:
        run_root = cancer_dir / str(run_id)
        if not run_root.exists():
            raise FileNotFoundError(f"run_id not found: {run_root}")
        return str(run_id), run_root

    runs = [p for p in cancer_dir.iterdir() if p.is_dir()]
    if not runs:
        raise RuntimeError(f"no run directory under {cancer_dir}")
    latest = max(runs, key=lambda p: p.stat().st_mtime)
    return latest.name, latest


def _safe_patch_id(patch_id: str) -> str:
    return patch_id.replace("/", "__")


def _mask_path_for_patch(masks_root: Path, patch_id: str) -> Path:
    return masks_root / f"{_safe_patch_id(patch_id)}.npy"


def _resolve_image_path(cfg: Dict[str, Any], image_path_str: str, patch_id: str) -> Path:
    p = Path(str(image_path_str))
    if p.exists():
        return p

    s = str(p)
    candidates: List[Path] = []

    # Legacy -> new root migration fallback.
    candidates.append(Path(s.replace("/export/home/bs2021/haocheng/3DReconstruction/Raw_Data/", "/export/home/bs2021/haocheng/Data/3DReconstruction/Raw_Data/")))
    candidates.append(Path(s.replace("/export/home/bs2021/haocheng/3DReconstruction/", "/export/home/bs2021/haocheng/Data/3DReconstruction/")))

    # Rebuild from configured patchify output root.
    patchify_out = cfg.get("patchify", {}).get("output_root", None)
    if patchify_out:
        candidates.append(Path(str(patchify_out)) / "images" / f"{patch_id}.png")

    # Rebuild from manifest directory parent.
    manifest_path = Path(str(cfg.get("manifest_path", "")))
    if manifest_path.name:
        candidates.append(manifest_path.parent.parent / "images" / f"{patch_id}.png")

    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"missing image_path: {p}")


def _label_color(cid: int) -> Tuple[int, int, int]:
    return (
        int(40 + (37 * cid) % 200),
        int(40 + (73 * cid) % 200),
        int(40 + (109 * cid) % 200),
    )


def _otsu_threshold(values: np.ndarray, n_bins: int = 128) -> float:
    v = np.asarray(values, dtype=np.float32)
    if v.size == 0:
        return 0.0
    vmin = float(np.min(v))
    vmax = float(np.max(v))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return vmin

    bins = int(max(16, min(n_bins, max(16, int(np.sqrt(v.size)) * 4))))
    hist, edges = np.histogram(v, bins=bins, range=(vmin, vmax))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return float(np.mean(v))

    centers = (edges[:-1] + edges[1:]) * 0.5
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu = np.cumsum(hist * centers)
    mu_t = mu[-1]

    denom = w0 * w1
    valid = denom > 0
    sigma_b2 = np.zeros_like(denom, dtype=np.float64)
    sigma_b2[valid] = ((mu_t * w0[valid] - mu[valid]) ** 2) / denom[valid]
    idx = int(np.argmax(sigma_b2))
    return float(centers[idx])


def _select_nucleus_pixels_auto(score: np.ndarray) -> np.ndarray:
    n = int(score.size)
    if n <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n <= 8:
        return np.arange(n, dtype=np.int64)

    thr = _otsu_threshold(score)
    sel = np.flatnonzero(score >= thr)

    # Auto fallback for flat/unimodal cells: use robust threshold.
    if sel.size < 8:
        med = float(np.median(score))
        mad = float(np.median(np.abs(score - med)))
        robust_sigma = 1.4826 * mad
        thr2 = med + 0.5 * robust_sigma
        sel = np.flatnonzero(score >= thr2)

    # If still too small, keep strongest few pixels.
    if sel.size < 8:
        k = min(8, n)
        sel = np.argpartition(score, -k)[-k:]

    # If selection is unrealistically broad, tighten by high quantile.
    if sel.size > int(0.9 * n):
        q = float(np.quantile(score, 0.75))
        sel = np.flatnonzero(score >= q)
        if sel.size < 8:
            k = min(8, n)
            sel = np.argpartition(score, -k)[-k:]

    return np.asarray(sel, dtype=np.int64)


def _compute_nuclei_mask_centers(patch_id: str, masks: np.ndarray) -> List[Dict[str, Any]]:
    if masks.ndim != 2:
        raise ValueError(f"mask ndim must be 2, got {masks.ndim}")

    if masks.size == 0:
        return []

    h, w = masks.shape
    labels = masks.reshape(-1).astype(np.int64, copy=False)
    nz_idx = np.flatnonzero(labels > 0)
    if nz_idx.size == 0:
        return []

    nz_labels = labels[nz_idx]
    max_label = int(nz_labels.max())
    counts = np.bincount(nz_labels, minlength=max_label + 1)

    ys = (nz_idx // w).astype(np.float64)
    xs = (nz_idx % w).astype(np.float64)
    sum_x = np.bincount(nz_labels, weights=xs, minlength=max_label + 1)
    sum_y = np.bincount(nz_labels, weights=ys, minlength=max_label + 1)

    rows: List[Dict[str, Any]] = []
    valid_labels = np.nonzero(counts[1:] > 0)[0] + 1
    for lab in valid_labels.tolist():
        area = int(counts[lab])
        rows.append(
            {
                "patch_id": patch_id,
                "cell_id": int(lab - 1),
                "label_id": int(lab),
                "mask_area_px": area,
                "centroid_x": float(sum_x[lab] / float(area)),
                "centroid_y": float(sum_y[lab] / float(area)),
            }
        )
    return rows


def _process_one_patch_centers(patch_id: str, mask_path_str: str) -> Dict[str, Any]:
    try:
        mask_path = Path(mask_path_str)
        if not mask_path.exists():
            raise FileNotFoundError(f"missing mask npy: {mask_path}")
        masks = np.load(mask_path, allow_pickle=False)
        if masks.ndim != 2:
            masks = np.squeeze(masks)
        masks = np.asarray(masks, dtype=np.int32)
        rows = _compute_nuclei_mask_centers(patch_id=patch_id, masks=masks)
        return {"ok": True, "patch_id": patch_id, "rows": rows, "n_masks": len(rows)}
    except Exception as e:
        return {"ok": False, "patch_id": patch_id, "error": str(e)}


def _compute_patch_mask_center(patch_id: str, masks: np.ndarray) -> Dict[str, Any]:
    yy, xx = np.where(masks > 0)
    area = int(yy.size)
    if area <= 0:
        return {
            "patch_id": patch_id,
            "mask_area_px": 0,
            "mask_centroid_x": np.nan,
            "mask_centroid_y": np.nan,
            "mask_eq_radius_px": 0.0,
        }
    cx = float(np.mean(xx))
    cy = float(np.mean(yy))
    r = float(math.sqrt(area / math.pi))
    return {
        "patch_id": patch_id,
        "mask_area_px": area,
        "mask_centroid_x": cx,
        "mask_centroid_y": cy,
        "mask_eq_radius_px": r,
    }


def _render_mask_rgb(masks: np.ndarray) -> np.ndarray:
    h, w = masks.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    labels = np.unique(masks)
    labels = labels[labels > 0]
    for lab in labels.tolist():
        color = _label_color(int(lab))
        out[masks == int(lab)] = np.array(color, dtype=np.uint8)

    # draw boundaries in white
    b = np.zeros_like(masks, dtype=bool)
    b[1:, :] |= masks[1:, :] != masks[:-1, :]
    b[:-1, :] |= masks[:-1, :] != masks[1:, :]
    b[:, 1:] |= masks[:, 1:] != masks[:, :-1]
    b[:, :-1] |= masks[:, :-1] != masks[:, 1:]
    b &= masks > 0
    out[b] = np.array([255, 255, 255], dtype=np.uint8)
    return out


def _render_overlay(
    image_rgb: np.ndarray,
    masks: np.ndarray,
    center_rows: pd.DataFrame,
) -> np.ndarray:
    base = Image.fromarray(image_rgb.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(base, mode="RGBA")

    # draw mask boundaries (green)
    b = np.zeros_like(masks, dtype=bool)
    b[1:, :] |= masks[1:, :] != masks[:-1, :]
    b[:-1, :] |= masks[:-1, :] != masks[1:, :]
    b[:, 1:] |= masks[:, 1:] != masks[:, :-1]
    b[:, :-1] |= masks[:, :-1] != masks[:, 1:]
    b &= masks > 0
    yy, xx = np.where(b)
    for y, x in zip(yy.tolist(), xx.tolist()):
        draw.point((x, y), fill=(40, 255, 80, 220))

    # draw equivalent centers (yellow)
    for _, r in center_rows.iterrows():
        cx = float(r["centroid_x"])
        cy = float(r["centroid_y"])
        draw.ellipse((cx - 2.0, cy - 2.0, cx + 2.0, cy + 2.0), fill=(255, 225, 60, 255))

    return np.asarray(base, dtype=np.uint8)


def _write_contact_sheet(rows: List[Dict[str, Path]], out_path: Path, tile_wh: Tuple[int, int] = (256, 256)) -> None:
    if not rows:
        return
    tw, th = tile_wh
    n_rows = len(rows)
    canvas = Image.new("RGB", (tw * 3, th * n_rows), color=(20, 20, 20))
    for i, r in enumerate(rows):
        y0 = i * th
        raw = Image.open(r["raw"]).convert("RGB").resize((tw, th), resample=Image.Resampling.BILINEAR)
        mask = Image.open(r["mask"]).convert("RGB").resize((tw, th), resample=Image.Resampling.BILINEAR)
        over = Image.open(r["overlay"]).convert("RGB").resize((tw, th), resample=Image.Resampling.BILINEAR)
        canvas.paste(raw, (0, y0))
        canvas.paste(mask, (tw, y0))
        canvas.paste(over, (tw * 2, y0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_cellpose_geometry_viz(
    cfg: Dict[str, Any],
    run_id: Optional[str],
    limit: int,
    logger,
    workers: int = 12,
) -> Dict[str, Any]:
    cancer = str(cfg["cancer_type"]).upper()
    output_root = Path(str(cfg["output_root"]))
    resolved_run_id, run_root = _resolve_run_root(output_root=output_root, cancer=cancer, run_id=run_id)
    out_dirs = _ensure_dirs(run_root)

    manifest_path = Path(str(cfg["manifest_path"]))
    manifest = pd.read_csv(manifest_path)
    if "patch_id" not in manifest.columns or "image_path" not in manifest.columns:
        raise ValueError("manifest must contain patch_id and image_path")
    manifest = manifest.drop_duplicates(subset=["patch_id"]).reset_index(drop=True)

    masks_root = run_root / "Cellpose" / "masks_npy"
    if not masks_root.exists():
        raise FileNotFoundError(f"mask root not found: {masks_root}")

    limit = max(1, int(limit))
    workers = max(1, int(workers))
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    nuclei_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, str]] = []
    vis_candidates: List[str] = []

    manifest_map = manifest.set_index("patch_id")
    patch_ids = manifest["patch_id"].astype(str).tolist()

    logger.info(
        "cellpose-geometry start run_id=%s patches_in_manifest=%d workers=%d",
        resolved_run_id,
        len(patch_ids),
        workers,
    )
    jobs = [(patch_id, str(_mask_path_for_patch(masks_root, patch_id))) for patch_id in patch_ids]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut2pid = {ex.submit(_process_one_patch_centers, pid, mpath): pid for pid, mpath in jobs}
        for i, fut in enumerate(as_completed(fut2pid), start=1):
            res = fut.result()
            patch_id = str(res.get("patch_id", fut2pid[fut]))
            if res.get("ok", False):
                rows = res.get("rows", [])
                nuclei_rows.extend(rows)
                vis_candidates.append(patch_id)
                if i <= 5 or i % 200 == 0:
                    logger.info("patch %d/%d id=%s masks=%d", i, len(patch_ids), patch_id, int(res.get("n_masks", 0)))
            else:
                fail_rows.append({"patch_id": patch_id, "error": str(res.get("error", "unknown_error"))})

    nuclei_df = pd.DataFrame(
        nuclei_rows,
        columns=[
            "patch_id",
            "cell_id",
            "label_id",
            "mask_area_px",
            "centroid_x",
            "centroid_y",
        ],
    )

    nuclei_parquet = out_dirs.tables / "nuclei_mask_centers.parquet"
    nuclei_csv = out_dirs.tables / "nuclei_mask_centers.csv"
    nuclei_df.to_parquet(nuclei_parquet, index=False)
    nuclei_df.to_csv(nuclei_csv, index=False)

    fail_csv = out_dirs.meta / "failures.csv"
    pd.DataFrame(fail_rows, columns=["patch_id", "error"]).to_csv(fail_csv, index=False)

    selected_ids: List[str] = []
    if vis_candidates:
        n = min(limit, len(vis_candidates))
        choose = rng.choice(len(vis_candidates), size=n, replace=False)
        selected_ids = [vis_candidates[int(i)] for i in np.sort(choose)]
    selected_df = pd.DataFrame({"patch_id": selected_ids, "seed": seed, "limit": limit})
    selected_csv = out_dirs.tables / "selected_20.csv"
    selected_df.to_csv(selected_csv, index=False)

    triplet_rows: List[Dict[str, Path]] = []

    for patch_id in selected_ids:
        try:
            image_path = _resolve_image_path(
                cfg=cfg,
                image_path_str=str(manifest_map.loc[patch_id, "image_path"]),
                patch_id=patch_id,
            )
            mask_path = _mask_path_for_patch(masks_root, patch_id)
            image = np.asarray(Image.open(image_path).convert("RGB"))
            masks = np.load(mask_path, allow_pickle=False)
            if masks.ndim != 2:
                masks = np.squeeze(masks)
            masks = np.asarray(masks, dtype=np.int32)

            center_rows = nuclei_df[nuclei_df["patch_id"] == patch_id].reset_index(drop=True)

            patch_dir = out_dirs.triplets / patch_id
            patch_dir.mkdir(parents=True, exist_ok=True)

            raw_png = patch_dir / "raw.png"
            mask_png = patch_dir / "mask.png"
            overlay_png = patch_dir / "overlay.png"

            Image.fromarray(image.astype(np.uint8)).save(raw_png)
            Image.fromarray(_render_mask_rgb(masks)).save(mask_png)
            Image.fromarray(_render_overlay(image, masks=masks, center_rows=center_rows)).save(overlay_png)

            triplet_rows.append({"raw": raw_png, "mask": mask_png, "overlay": overlay_png})
        except Exception as e:
            fail_rows.append({"patch_id": patch_id, "error": f"visualization_failed: {e}"})

    sheet_png = out_dirs.figures / "contact_sheet_20x3.png"
    _write_contact_sheet(triplet_rows, out_path=sheet_png, tile_wh=(256, 256))

    summary = {
        "run_id": resolved_run_id,
        "run_root": str(run_root),
        "manifest_path": str(manifest_path),
        "n_manifest_patches": int(len(patch_ids)),
        "n_processed_patches": int(len(vis_candidates)),
        "n_failed_patches": int(len(fail_rows)),
        "n_mask_rows": int(len(nuclei_df)),
        "n_selected_for_viz": int(len(selected_ids)),
        "sheet_png": str(sheet_png),
        "tables_dir": str(out_dirs.tables),
        "triplets_dir": str(out_dirs.triplets),
    }
    (out_dirs.meta / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.DataFrame(fail_rows, columns=["patch_id", "error"]).to_csv(fail_csv, index=False)

    logger.info(
        "cellpose-geometry done run_id=%s processed=%d failed=%d masks=%d selected=%d",
        resolved_run_id,
        len(vis_candidates),
        len(fail_rows),
        len(nuclei_df),
        len(selected_ids),
    )
    return summary
