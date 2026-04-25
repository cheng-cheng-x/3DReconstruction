from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .io_utils import Dirs, load_config, write_json


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return default
        return int(x)
    except Exception:
        return default


def _sample_unique_positions(
    rng: np.random.Generator,
    *,
    candidates: List[Tuple[int, int]],
    k: int,
) -> List[Tuple[int, int]]:
    if k <= 0 or not candidates:
        return []
    if k >= len(candidates):
        rng.shuffle(candidates)
        return candidates[:k]
    idx = rng.choice(len(candidates), size=int(k), replace=False)
    return [candidates[int(i)] for i in idx.tolist()]


def _overlap_candidates(
    w: int,
    h: int,
    *,
    window: int,
    stride: int,
    margin: int,
    orientation: str,
) -> List[Tuple[int, int]]:
    # return list of valid (row, col) for the FIRST window top-left.
    # second window is offset by (0,stride) or (stride,0).
    w_eff0 = margin
    h_eff0 = margin
    w_eff1 = w - margin
    h_eff1 = h - margin
    out: List[Tuple[int, int]] = []
    if orientation == "h":
        span_w = window + stride
        # r in [margin, h-margin-window]
        r_max = h_eff1 - window
        c_max = w_eff1 - span_w
        if r_max < h_eff0 or c_max < w_eff0:
            return []
        # step conservative to avoid too-dense sampling; still candidates plenty
        for r in range(h_eff0, r_max + 1, window):
            for c in range(w_eff0, c_max + 1, span_w):
                out.append((r, c))
        return out
    if orientation == "v":
        span_h = window + stride
        r_max = h_eff1 - span_h
        c_max = w_eff1 - window
        if r_max < h_eff0 or c_max < w_eff0:
            return []
        for r in range(h_eff0, r_max + 1, span_h):
            for c in range(w_eff0, c_max + 1, window):
                out.append((r, c))
        return out
    raise ValueError(f"unknown orientation={orientation}")


def _multiscale_candidates(
    w: int,
    h: int,
    *,
    max_size: int,
    margin: int,
) -> List[Tuple[int, int]]:
    # candidates are centers (cy,cx) on a coarse grid such that max window fits
    # derived top-left for max_size is (cy-max_size/2, cx-max_size/2)
    half = max_size // 2
    x0 = margin + half
    y0 = margin + half
    x1 = w - margin - half
    y1 = h - margin - half
    if x1 < x0 or y1 < y0:
        return []
    out: List[Tuple[int, int]] = []
    step = max_size  # non-overlap of max windows
    for cy in range(y0, y1 + 1, step):
        for cx in range(x0, x1 + 1, step):
            out.append((cy, cx))
    return out


def run(cfg_path: Path) -> Path:
    raw = load_config(cfg_path)
    task_name = str(raw.get("task_name", "")).strip()
    if not task_name:
        raise ValueError("task_name required")
    seed = int(raw.get("seed", 42))
    out_root = Path(raw["out_root"])
    dirs = Dirs.make(out_root)

    quota_csv = dirs.meta / "roi_quota.csv"
    eligible_csv = dirs.meta / "roi_eligible.csv"
    if not quota_csv.is_file():
        raise FileNotFoundError(f"missing quota: {quota_csv} (run allocate_quota first)")
    if not eligible_csv.is_file():
        raise FileNotFoundError(f"missing eligible: {eligible_csv} (run roi_eligibility first)")

    qdf = pd.read_csv(quota_csv)
    edf = pd.read_csv(eligible_csv)
    if qdf.empty:
        raise RuntimeError("quota csv empty")
    if edf.empty:
        raise RuntimeError("eligible csv empty")

    # join dimensions/link_path
    # keep only dims here to avoid link_path suffix collisions after merge
    keep_cols = ["roi_id", "width", "height"]
    dim_df = edf[keep_cols].drop_duplicates(subset=["roi_id"]).reset_index(drop=True)
    qdf = qdf.merge(dim_df, on="roi_id", how="left", validate="many_to_one")
    if qdf["width"].isna().any() or qdf["height"].isna().any():
        miss = qdf[qdf["width"].isna() | qdf["height"].isna()][["roi_id"]].drop_duplicates().head(5)
        raise RuntimeError(f"missing width/height for some ROI in quota; example: {miss.to_dict(orient='records')}")

    rng = _rng(seed)

    is_overlap = "stride" in raw and "window_size" in raw
    is_multiscale = "sizes" in raw
    if is_overlap and is_multiscale:
        raise ValueError("config must be either overlap or multiscale")
    if not (is_overlap or is_multiscale):
        raise ValueError("cannot infer task kind")

    windows: List[Dict[str, Any]] = []
    if is_overlap:
        window = int(raw.get("window_size", 1000))
        stride = int(raw.get("stride", 500))
        margin = int(raw.get("margin", 50))
        pair_idx = 0
        for rec in qdf.to_dict(orient="records"):
            roi_id = str(rec["roi_id"])
            sp = str(rec.get("split", ""))
            cd = str(rec.get("class_dir", ""))
            link_path = str(rec.get("link_path", ""))
            w = _safe_int(rec.get("width"))
            h = _safe_int(rec.get("height"))
            n_pairs = int(rec.get("units_to_sample", 0))
            if n_pairs <= 0:
                continue
            # choose orientation based on eligibility flags
            ok_h = bool(edf.loc[edf["roi_id"] == roi_id, "ok_horizontal"].iloc[0]) if "ok_horizontal" in edf.columns else True
            ok_v = bool(edf.loc[edf["roi_id"] == roi_id, "ok_vertical"].iloc[0]) if "ok_vertical" in edf.columns else True
            cand_h = _overlap_candidates(w, h, window=window, stride=stride, margin=margin, orientation="h") if ok_h else []
            cand_v = _overlap_candidates(w, h, window=window, stride=stride, margin=margin, orientation="v") if ok_v else []
            # if both available, mix roughly half/half
            n_h = min(n_pairs, max(0, n_pairs // 2 + (1 if (n_pairs % 2 == 1) else 0))) if (cand_h and cand_v) else (n_pairs if cand_h else 0)
            n_v = n_pairs - n_h
            pos_h = _sample_unique_positions(rng, candidates=cand_h, k=n_h)
            pos_v = _sample_unique_positions(rng, candidates=cand_v, k=n_v)

            for (r0, c0) in pos_h:
                pair_idx += 1
                pid = f"pair{pair_idx:06d}"
                win_a = f"{roi_id}__r{r0:05d}_c{c0:05d}__s{window}"
                win_b = f"{roi_id}__r{r0:05d}_c{(c0+stride):05d}__s{window}"
                windows.append(
                    {
                        "window_id": win_a,
                        "task": task_name,
                        "kind": "overlap",
                        "pair_id": pid,
                        "size": int(window),
                        "split": sp,
                        "class_dir": cd,
                        "roi_id": roi_id,
                        "src_roi_path": link_path,
                        "row": int(r0),
                        "col": int(c0),
                    }
                )
                windows.append(
                    {
                        "window_id": win_b,
                        "task": task_name,
                        "kind": "overlap",
                        "pair_id": pid,
                        "size": int(window),
                        "split": sp,
                        "class_dir": cd,
                        "roi_id": roi_id,
                        "src_roi_path": link_path,
                        "row": int(r0),
                        "col": int(c0 + stride),
                    }
                )
            for (r0, c0) in pos_v:
                pair_idx += 1
                pid = f"pair{pair_idx:06d}"
                win_a = f"{roi_id}__r{r0:05d}_c{c0:05d}__s{window}"
                win_b = f"{roi_id}__r{(r0+stride):05d}_c{c0:05d}__s{window}"
                windows.append(
                    {
                        "window_id": win_a,
                        "task": task_name,
                        "kind": "overlap",
                        "pair_id": pid,
                        "size": int(window),
                        "split": sp,
                        "class_dir": cd,
                        "roi_id": roi_id,
                        "src_roi_path": link_path,
                        "row": int(r0),
                        "col": int(c0),
                    }
                )
                windows.append(
                    {
                        "window_id": win_b,
                        "task": task_name,
                        "kind": "overlap",
                        "pair_id": pid,
                        "size": int(window),
                        "split": sp,
                        "class_dir": cd,
                        "roi_id": roi_id,
                        "src_roi_path": link_path,
                        "row": int(r0 + stride),
                        "col": int(c0),
                    }
                )
    else:
        sizes = [int(x) for x in raw.get("sizes", [500, 1000, 2000])]
        sizes = sorted(set(sizes))
        if 1000 not in sizes:
            raise ValueError("multiscale sizes must include 1000")
        margin = int(raw.get("margin", 50))
        max_size = int(max(sizes))
        anchor_idx = 0
        for rec in qdf.to_dict(orient="records"):
            roi_id = str(rec["roi_id"])
            sp = str(rec.get("split", ""))
            cd = str(rec.get("class_dir", ""))
            link_path = str(rec.get("link_path", ""))
            w = _safe_int(rec.get("width"))
            h = _safe_int(rec.get("height"))
            n_anchor = int(rec.get("units_to_sample", 0))
            if n_anchor <= 0:
                continue
            cand = _multiscale_candidates(w, h, max_size=max_size, margin=margin)
            centers = _sample_unique_positions(rng, candidates=cand, k=n_anchor)
            for (cy, cx) in centers:
                anchor_idx += 1
                aid = f"anchor{anchor_idx:06d}"
                for sz in sizes:
                    half = int(sz // 2)
                    r0 = int(cy - half)
                    c0 = int(cx - half)
                    wid = f"{roi_id}__r{r0:05d}_c{c0:05d}__s{sz}"
                    windows.append(
                        {
                            "window_id": wid,
                            "task": task_name,
                            "kind": "multiscale",
                            "anchor_id": aid,
                            "size": int(sz),
                            "split": sp,
                            "class_dir": cd,
                            "roi_id": roi_id,
                            "src_roi_path": link_path,
                            "row": int(r0),
                            "col": int(c0),
                            "center_y": int(cy),
                            "center_x": int(cx),
                        }
                    )

    out_parquet = dirs.meta / "windows_manifest.parquet"
    wdf = pd.DataFrame(windows)
    if wdf.empty:
        raise RuntimeError("windows manifest empty (check quota/eligibility)")
    wdf.to_parquet(out_parquet, index=False)
    write_json(
        dirs.meta / "windows_manifest_summary.json",
        {
            "task_name": task_name,
            "n_windows": int(len(wdf)),
            "n_rois": int(wdf["roi_id"].nunique()),
            "n_pairs": int(wdf["pair_id"].nunique()) if "pair_id" in wdf.columns else 0,
            "n_anchors": int(wdf["anchor_id"].nunique()) if "anchor_id" in wdf.columns else 0,
            "out_parquet": str(out_parquet),
        },
    )
    return out_parquet


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Sample windows within eligible ROIs according to per-ROI quotas")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

