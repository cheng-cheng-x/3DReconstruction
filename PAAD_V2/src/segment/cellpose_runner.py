from __future__ import annotations

import math
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from ..io.manifest_io import load_manifest, write_nuclei_parquet, write_patch_index_parquet
from ..io.npy_store import NpyWriter
from ..qc.nuclei_qc import validate_nuclei_rows


def _init_cellpose_model(use_gpu: bool, model_type: Optional[str], pretrained_model: Optional[str]):
    from cellpose import models  # type: ignore

    if hasattr(models, "Cellpose"):
        mt = model_type if model_type is not None else "nuclei"
        return models.Cellpose(model_type=mt, gpu=use_gpu)
    if hasattr(models, "CellposeModel"):
        kwargs = {"gpu": use_gpu}
        if model_type is not None:
            kwargs["model_type"] = model_type
        if pretrained_model is not None:
            kwargs["pretrained_model"] = pretrained_model
        try:
            return models.CellposeModel(**kwargs)
        except TypeError:
            return models.CellposeModel(gpu=use_gpu)
    raise RuntimeError("unsupported Cellpose API")


def _eval_cellpose(image_rgb: np.ndarray, model, diameter: Optional[float]) -> Tuple[np.ndarray, Any, Any, Any]:
    out = model.eval(image_rgb, channels=[0, 0], diameter=diameter)
    if isinstance(out, (tuple, list)):
        masks = out[0]
        flows = out[1] if len(out) > 1 else None
        styles = out[2] if len(out) > 2 else None
        diams = out[3] if len(out) > 3 else None
    else:
        masks, flows, styles, diams = out, None, None, None

    masks = np.asarray(masks)
    if masks.ndim > 2:
        masks = np.squeeze(masks)
    if masks.ndim != 2:
        raise RuntimeError(f"unexpected mask ndim={masks.ndim}")
    return masks.astype(np.int32), flows, styles, diams


def _extract_nuclei_rows_vectorized(patch_id: str, masks: np.ndarray) -> List[Dict[str, Any]]:
    if masks.ndim != 2:
        raise ValueError(f"masks must be 2D, got {masks.ndim}D")
    if masks.size == 0:
        return []

    h, w = masks.shape
    labels = masks.reshape(-1).astype(np.int64, copy=False)
    max_label = int(labels.max()) if labels.size else 0
    if max_label <= 0:
        return []

    counts = np.bincount(labels, minlength=max_label + 1)
    nonzero = np.nonzero(labels > 0)[0]
    if nonzero.size == 0:
        return []

    nz_labels = labels[nonzero]
    ys = (nonzero // w).astype(np.float64)
    xs = (nonzero % w).astype(np.float64)

    sum_x = np.bincount(nz_labels, weights=xs, minlength=max_label + 1)
    sum_y = np.bincount(nz_labels, weights=ys, minlength=max_label + 1)

    rows: List[Dict[str, Any]] = []
    valid_labels = np.nonzero(counts[1:] > 0)[0] + 1
    for lab in valid_labels.tolist():
        area = float(counts[lab])
        if area <= 0:
            continue
        x = float(sum_x[lab] / area)
        y = float(sum_y[lab] / area)
        r_nuc = float(math.sqrt(area / math.pi))
        rows.append(
            {
                "patch_id": patch_id,
                "cell_id": int(lab - 1),
                "x": x,
                "y": y,
                "area": area,
                "r_nuc": r_nuc,
                "centroid_x": x,
                "centroid_y": y,
            }
        )
    return rows


def _resolve_postperf(seg_cfg: Dict[str, Any]) -> Dict[str, Any]:
    postperf = dict(seg_cfg.get("postperf", {}))
    mode = str(postperf.get("mode", "parquet_npy_fast")).strip().lower()
    if mode not in {"baseline", "fast_lossless", "fast_lossy", "parquet_npy_fast"}:
        mode = "parquet_npy_fast"

    if mode in {"fast_lossy", "parquet_npy_fast"}:
        flow_dtype = str(postperf.get("flow_dtype", "float16")).lower()
    else:
        flow_dtype = str(postperf.get("flow_dtype", "float32")).lower()

    if flow_dtype not in {"float16", "float32"}:
        flow_dtype = "float16"

    queue_size = max(2, int(postperf.get("queue_size", 16)))
    post_workers = max(1, int(postperf.get("post_workers", 2)))
    keep_flows = bool(postperf.get("keep_flows", True))
    keep_styles = bool(postperf.get("keep_styles", False))

    return {
        "mode": mode,
        "flow_dtype": flow_dtype,
        "queue_size": queue_size,
        "post_workers": post_workers,
        "keep_flows": keep_flows,
        "keep_styles": keep_styles,
    }


def _infer_one_patch(
    row: pd.Series,
    idx: int,
    total: int,
    model,
    diameter: Optional[float],
    infer_lock: threading.Lock,
) -> Dict[str, Any]:
    patch_id = str(row["patch_id"])
    image_path = Path(str(row["image_path"]))

    t0 = time.perf_counter()
    t_read = 0.0
    t_infer = 0.0
    worker = threading.current_thread().name

    try:
        s = time.perf_counter()
        image = np.asarray(Image.open(image_path).convert("RGB"))
        t_read = time.perf_counter() - s

        s = time.perf_counter()
        with infer_lock:
            masks, flows, styles, diams = _eval_cellpose(image, model=model, diameter=diameter)
        t_infer = time.perf_counter() - s

        return {
            "ok": True,
            "idx": idx,
            "total": total,
            "patch_id": patch_id,
            "image_path": str(image_path),
            "width": int(row["width"]),
            "height": int(row["height"]),
            "worker": worker,
            "masks": masks,
            "flows": flows,
            "styles": styles,
            "diams": diams,
            "read_s": round(t_read, 6),
            "infer_s": round(t_infer, 6),
            "infer_total_s": round(time.perf_counter() - t0, 6),
        }
    except Exception as e:
        return {
            "ok": False,
            "idx": idx,
            "total": total,
            "patch_id": patch_id,
            "image_path": str(image_path),
            "worker": worker,
            "error": str(e),
            "read_s": round(t_read, 6),
            "infer_s": round(t_infer, 6),
            "infer_total_s": round(time.perf_counter() - t0, 6),
        }


def _post_one_patch(infer_res: Dict[str, Any], npy_writer: NpyWriter) -> Dict[str, Any]:
    t0 = time.perf_counter()
    patch_id = str(infer_res["patch_id"])

    s = time.perf_counter()
    nuclei_rows = _extract_nuclei_rows_vectorized(patch_id=patch_id, masks=infer_res["masks"])
    bad_x, bad_y, bad_r = validate_nuclei_rows(nuclei_rows, width=int(infer_res["width"]), height=int(infer_res["height"]))
    extract_s = time.perf_counter() - s

    s = time.perf_counter()
    save_info = npy_writer.write_patch(
        patch_id=patch_id,
        mask=infer_res["masks"],
        flows=infer_res.get("flows"),
    )
    save_total_s = time.perf_counter() - s

    save_mask_s = round(save_total_s, 6)
    save_flow_s = 0.0
    if npy_writer.keep_flows and save_info.get("flow_path"):
        # We only have one save call; split timing conservatively for reporting.
        save_mask_s = round(save_total_s * 0.5, 6)
        save_flow_s = round(save_total_s - save_mask_s, 6)

    total_s = time.perf_counter() - t0
    return {
        "ok": True,
        "idx": infer_res["idx"],
        "total": infer_res["total"],
        "patch_id": patch_id,
        "image_path": infer_res["image_path"],
        "worker": infer_res["worker"],
        "nuclei_rows": nuclei_rows,
        "qc_row": {
            "patch_id": patch_id,
            "n_cells": len(nuclei_rows),
            "bad_x": bad_x,
            "bad_y": bad_y,
            "bad_r": bad_r,
        },
        "stat_row": {
            "patch_id": patch_id,
            "worker": infer_res["worker"],
            "backend": "cellpose",
            "n_cells": len(nuclei_rows),
            "read_s": float(infer_res["read_s"]),
            "infer_s": float(infer_res["infer_s"]),
            "extract_s": round(extract_s, 6),
            "save_mask_s": save_mask_s,
            "save_flow_s": save_flow_s,
            "parquet_s": 0.0,
            "post_s": round(extract_s + save_total_s, 6),
            "total_s": round(float(infer_res["read_s"]) + float(infer_res["infer_s"]) + extract_s + save_total_s, 6),
            "queue_wait_s": 0.0,
        },
        "patch_index_row": {
            "patch_id": patch_id,
            "mask_path": save_info["mask_path"],
            "flow_path": save_info["flow_path"],
            "n_cells": len(nuclei_rows),
            "mask_shape": str(save_info["mask_shape"]),
            "flow_shape": str(save_info["flow_shape"]),
            "flow_dtype": str(save_info["flow_dtype"]),
            "mask_dtype": str(save_info["mask_dtype"]),
            "save_mode": str(save_info["save_mode"]),
            "status": "ok",
            "elapsed_ms": round(total_s * 1000.0, 3),
            "backend": "cellpose",
        },
    }


def run_segment_nuclei(cfg: Dict[str, Any], dirs, logger) -> Dict[str, Any]:
    manifest_path = Path(str(cfg["manifest_path"]))
    manifest = load_manifest(manifest_path)
    cancer = str(cfg["cancer_type"]).upper()

    seg_cfg = cfg.get("segmentation", {})
    use_gpu = bool(seg_cfg.get("gpu", True))
    model_type = seg_cfg.get("model_type", None)
    pretrained_model = seg_cfg.get("pretrained_model", "cpsam")
    diameter = seg_cfg.get("diameter", None)
    allow_fallback = bool(seg_cfg.get("allow_fallback", False))
    num_workers = max(1, int(seg_cfg.get("num_workers", 4)))
    postperf = _resolve_postperf(seg_cfg)

    if allow_fallback:
        raise ValueError("V2 segmentation requires allow_fallback=false for pure Cellpose provenance")

    logger.info(
        (
            "segment start cancer=%s n_patches=%d gpu=%s model_type=%s pretrained_model=%s num_workers=%d "
            "parallel_enabled=%s postperf.mode=%s postperf.flow_dtype=%s "
            "postperf.queue_size=%d postperf.post_workers=%d postperf.keep_flows=%s postperf.keep_styles=%s"
        ),
        cancer,
        len(manifest),
        use_gpu,
        str(model_type),
        str(pretrained_model),
        num_workers,
        bool(num_workers > 1),
        postperf["mode"],
        postperf["flow_dtype"],
        postperf["queue_size"],
        postperf["post_workers"],
        postperf["keep_flows"],
        postperf["keep_styles"],
    )

    model = _init_cellpose_model(use_gpu=use_gpu, model_type=model_type, pretrained_model=pretrained_model)
    infer_lock = threading.Lock()
    npy_writer = NpyWriter(
        masks_root=dirs.cellpose_masks_npy,
        flows_root=dirs.cellpose_flows_npy,
        flow_dtype=postperf["flow_dtype"],
        keep_flows=postperf["keep_flows"],
        keep_styles=postperf["keep_styles"],
        save_mode=postperf["mode"],
    )

    nuclei_rows: List[Dict[str, Any]] = []
    qc_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []
    stat_rows: List[Dict[str, Any]] = []
    patch_index_rows: List[Dict[str, Any]] = []

    total = len(manifest)
    t_all = time.perf_counter()

    iterator = manifest.iterrows()
    infer_pending = set()
    post_pending = set()
    max_infer_pending = max(num_workers * 4, num_workers + 1)

    backpressure_count = 0
    max_post_pending = 0

    def _collect_post_done(done_set) -> None:
        nonlocal nuclei_rows, qc_rows, fail_rows, stat_rows, patch_index_rows
        for fut in done_set:
            queue_wait_s = float(getattr(fut, "_queue_wait_s", 0.0))
            try:
                res = fut.result()
            except Exception as e:
                fail_rows.append({"patch_id": "unknown", "image_path": "", "error": f"post_fut_error: {e}"})
                continue
            if res["ok"]:
                res["stat_row"]["queue_wait_s"] = round(queue_wait_s, 6)
                nuclei_rows.extend(res["nuclei_rows"])
                qc_rows.append(res["qc_row"])
                stat_rows.append(res["stat_row"])
                patch_index_rows.append(res["patch_index_row"])
                logger.info(
                    (
                        "patch %d/%d id=%s worker=%s cells=%d read=%.3fs infer=%.3fs extract=%.3fs "
                        "save_mask=%.3fs save_flow=%.3fs post=%.3fs total=%.3fs"
                    ),
                    res["idx"] + 1,
                    res["total"],
                    res["patch_id"],
                    res["worker"],
                    res["qc_row"]["n_cells"],
                    res["stat_row"]["read_s"],
                    res["stat_row"]["infer_s"],
                    res["stat_row"]["extract_s"],
                    res["stat_row"]["save_mask_s"],
                    res["stat_row"]["save_flow_s"],
                    res["stat_row"]["post_s"],
                    res["stat_row"]["total_s"],
                )
            else:
                if "stat_row" in res:
                    res["stat_row"]["queue_wait_s"] = round(queue_wait_s, 6)
                    stat_rows.append(res["stat_row"])
                fail_rows.append(
                    {
                        "patch_id": res.get("patch_id", "unknown"),
                        "image_path": res.get("image_path", ""),
                        "error": res.get("error", "post_failed"),
                    }
                )
                patch_index_rows.append(res.get("patch_index_row", {}))
                logger.error(
                    "patch %d/%d id=%s worker=%s FAILED err=%s",
                    int(res.get("idx", -1)) + 1,
                    int(res.get("total", total)),
                    res.get("patch_id", "unknown"),
                    res.get("worker", "unknown"),
                    res.get("error", "post_failed"),
                )

    with ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="segv2_infer") as infer_ex, ThreadPoolExecutor(
        max_workers=int(postperf["post_workers"]), thread_name_prefix="segv2_post"
    ) as post_ex:
        while True:
            while len(infer_pending) < max_infer_pending:
                try:
                    idx, row = next(iterator)
                except StopIteration:
                    break
                infer_pending.add(
                    infer_ex.submit(
                        _infer_one_patch,
                        row=row,
                        idx=int(idx),
                        total=total,
                        model=model,
                        diameter=diameter,
                        infer_lock=infer_lock,
                    )
                )

            if infer_pending:
                done_infer, infer_pending = wait(infer_pending, return_when=FIRST_COMPLETED)
            else:
                done_infer = set()

            for fut in done_infer:
                res = fut.result()
                if not res["ok"]:
                    fail_rows.append(
                        {
                            "patch_id": res["patch_id"],
                            "image_path": res["image_path"],
                            "error": res["error"],
                        }
                    )
                    stat_rows.append(
                        {
                            "patch_id": res["patch_id"],
                            "worker": res["worker"],
                            "backend": "cellpose",
                            "n_cells": 0,
                            "read_s": float(res["read_s"]),
                            "infer_s": float(res["infer_s"]),
                            "extract_s": 0.0,
                            "save_mask_s": 0.0,
                            "save_flow_s": 0.0,
                            "parquet_s": 0.0,
                            "post_s": 0.0,
                            "total_s": float(res["infer_total_s"]),
                            "queue_wait_s": 0.0,
                        }
                    )
                    patch_index_rows.append(
                        {
                            "patch_id": res["patch_id"],
                            "mask_path": "",
                            "flow_path": "",
                            "n_cells": 0,
                            "mask_shape": "",
                            "flow_shape": "",
                            "flow_dtype": postperf["flow_dtype"],
                            "mask_dtype": "",
                            "save_mode": postperf["mode"],
                            "status": "failed",
                            "elapsed_ms": round(float(res["infer_total_s"]) * 1000.0, 3),
                            "backend": "cellpose",
                        }
                    )
                    logger.error(
                        "patch %d/%d id=%s worker=%s FAILED err=%s",
                        res["idx"] + 1,
                        res["total"],
                        res["patch_id"],
                        res["worker"],
                        res["error"],
                    )
                    continue

                t_queue_start = time.perf_counter()
                while len(post_pending) >= int(postperf["queue_size"]):
                    backpressure_count += 1
                    if backpressure_count <= 5 or backpressure_count % 20 == 0:
                        logger.info(
                            "post queue backpressure pending=%d queue_size=%d backpressure_count=%d",
                            len(post_pending),
                            int(postperf["queue_size"]),
                            backpressure_count,
                        )
                    done_post, post_pending = wait(post_pending, return_when=FIRST_COMPLETED)
                    _collect_post_done(done_post)
                queue_wait_s = time.perf_counter() - t_queue_start

                fut_post = post_ex.submit(_post_one_patch, infer_res=res, npy_writer=npy_writer)
                setattr(fut_post, "_queue_wait_s", queue_wait_s)
                post_pending.add(fut_post)
                if len(post_pending) > max_post_pending:
                    max_post_pending = len(post_pending)

            if not infer_pending and not post_pending:
                break

            if (not infer_pending) and post_pending:
                done_post, post_pending = wait(post_pending, return_when=FIRST_COMPLETED)
                _collect_post_done(done_post)

        while post_pending:
            done_post, post_pending = wait(post_pending, return_when=FIRST_COMPLETED)
            _collect_post_done(done_post)

    t_parquet_start = time.perf_counter()
    write_nuclei_parquet(nuclei_rows, dirs.predictions / "nuclei.parquet")
    write_patch_index_parquet(patch_index_rows, dirs.cellpose / "patch_index.parquet")
    parquet_s = time.perf_counter() - t_parquet_start

    if stat_rows:
        for r in stat_rows:
            r["parquet_s"] = round(parquet_s, 6)

    pd.DataFrame(qc_rows, columns=["patch_id", "n_cells", "bad_x", "bad_y", "bad_r"]).to_csv(
        dirs.meta / "nuclei_qc.csv", index=False
    )
    pd.DataFrame(fail_rows, columns=["patch_id", "image_path", "error"]).to_csv(
        dirs.meta / "segment_failures.csv", index=False
    )
    pd.DataFrame(
        stat_rows,
        columns=[
            "patch_id",
            "worker",
            "backend",
            "n_cells",
            "read_s",
            "infer_s",
            "extract_s",
            "save_mask_s",
            "save_flow_s",
            "parquet_s",
            "post_s",
            "total_s",
            "queue_wait_s",
        ],
    ).to_csv(dirs.meta / "segment_patch_stats.csv", index=False)

    params = {
        "backend": "cellpose",
        "gpu": use_gpu,
        "model_type": model_type,
        "pretrained_model": pretrained_model,
        "diameter": diameter,
        "allow_fallback": allow_fallback,
        "num_workers": num_workers,
        "parallel_enabled": bool(num_workers > 1),
        "save_mode": postperf["mode"],
        "keep_flows": postperf["keep_flows"],
        "keep_styles": postperf["keep_styles"],
        "flow_dtype": postperf["flow_dtype"],
        "postperf": postperf,
        "backpressure_count": int(backpressure_count),
        "max_post_pending": int(max_post_pending),
        "parquet_write_s": round(parquet_s, 6),
    }
    import yaml

    (dirs.cellpose / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")

    elapsed = time.perf_counter() - t_all
    logger.info(
        (
            "segment done cancer=%s nuclei_rows=%d failures=%d elapsed_total=%.3fs "
            "parquet_s=%.3fs backpressure_count=%d max_post_pending=%d"
        ),
        cancer,
        len(nuclei_rows),
        len(fail_rows),
        elapsed,
        parquet_s,
        backpressure_count,
        max_post_pending,
    )

    return {
        "nuclei_parquet": str(dirs.predictions / "nuclei.parquet"),
        "patch_index_parquet": str(dirs.cellpose / "patch_index.parquet"),
        "n_failures": len(fail_rows),
        "n_nuclei_rows": len(nuclei_rows),
        "elapsed_s": round(elapsed, 3),
        "parquet_s": round(parquet_s, 3),
    }
