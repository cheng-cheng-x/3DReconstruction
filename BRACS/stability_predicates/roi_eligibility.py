from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import pandas as pd

from .io_utils import Dirs, load_config, map_project_path, write_json


TaskKind = Literal["overlap", "multiscale"]


@dataclass
class EligibleCfg:
    task_name: str
    seed: int
    organized_root: Path
    roi_manifest_csv: Path
    out_root: Path


def _read_roi_manifest(cfg: EligibleCfg) -> pd.DataFrame:
    man = map_project_path(cfg.organized_root / cfg.roi_manifest_csv).resolve()
    if not man.is_file():
        raise FileNotFoundError(f"roi manifest not found: {man}")
    df = pd.read_csv(man)
    for c in ["roi_id", "split_new", "class_dir"]:
        if c not in df.columns:
            raise ValueError(f"roi manifest missing column: {c}")
    # width/height are optional in earlier runs, but required here.
    for c in ["width", "height"]:
        if c not in df.columns:
            raise ValueError(f"roi manifest missing column: {c} (need ROI pixel size)")
    if "link_path" not in df.columns and "src_path" not in df.columns:
        raise ValueError("roi manifest must have link_path or src_path")
    return df


def _pick_roi_path(row: Dict[str, Any]) -> str:
    # Prefer link_path (Organized_v1 symlink) then src_path.
    for k in ("link_path", "src_path"):
        v = row.get(k, "")
        if v is None:
            continue
        s = str(v)
        if s and s.lower() != "nan":
            return s
    return ""


def _cap_multiscale(w: int, h: int, *, size: int, margin: int) -> int:
    # conservative: allow anchors on a size-grid inside [margin, dim-margin]
    # using non-overlapping max-size windows.
    w_eff = max(0, int(w) - 2 * int(margin))
    h_eff = max(0, int(h) - 2 * int(margin))
    if w_eff < size or h_eff < size:
        return 0
    return max(1, (w_eff // size) * (h_eff // size))


def _cap_overlap_pairs(w: int, h: int, *, window: int, stride: int, margin: int) -> Tuple[int, int]:
    # return (cap_horizontal_pairs, cap_vertical_pairs) conservative upper bounds
    w_eff = max(0, int(w) - 2 * int(margin))
    h_eff = max(0, int(h) - 2 * int(margin))
    if w_eff <= 0 or h_eff <= 0:
        return 0, 0

    # For horizontal pair: need window + stride width span (e.g. 1000+500=1500)
    span_w = int(window + stride)
    span_h = int(window + stride)

    cap_h = 0
    if w_eff >= span_w and h_eff >= window:
        # place pair anchors in a non-overlap fashion:
        # - along y: step = window
        # - along x: step = span_w (so pairs don't overlap each other)
        cap_h = max(1, (h_eff // window) * max(1, (w_eff // span_w)))

    cap_v = 0
    if h_eff >= span_h and w_eff >= window:
        cap_v = max(1, (w_eff // window) * max(1, (h_eff // span_h)))

    return int(cap_h), int(cap_v)


def run(cfg_path: Path) -> Path:
    raw = load_config(cfg_path)
    task_name = str(raw.get("task_name", "")).strip()
    if not task_name:
        raise ValueError("task_name required")
    seed = int(raw.get("seed", 42))
    organized_root = Path(raw["organized_root"])
    roi_manifest_csv = Path(raw.get("roi_manifest_csv", "meta/roi_manifest.csv"))
    out_root = Path(raw["out_root"])
    cfg = EligibleCfg(task_name, seed, organized_root, roi_manifest_csv, out_root)

    dirs = Dirs.make(out_root)
    df = _read_roi_manifest(cfg)

    # choose task kind by config keys
    is_overlap = "stride" in raw and "window_size" in raw
    is_multiscale = "sizes" in raw
    if is_overlap and is_multiscale:
        raise ValueError("config must be either overlap or multiscale (not both)")
    if not (is_overlap or is_multiscale):
        raise ValueError("cannot infer task kind: missing overlap(multiscale) keys")

    rows: List[Dict[str, Any]] = []
    if is_overlap:
        window = int(raw.get("window_size", 1000))
        stride = int(raw.get("stride", 500))
        margin = int(raw.get("margin", 50))
        min_w_h = int(raw.get("min_w_for_horizontal_pair", window + stride))
        min_h_h = int(raw.get("min_h_for_horizontal_pair", window))
        min_w_v = int(raw.get("min_w_for_vertical_pair", window))
        min_h_v = int(raw.get("min_h_for_vertical_pair", window + stride))

        for r in df.to_dict(orient="records"):
            w = int(r["width"]) if pd.notna(r["width"]) else 0
            h = int(r["height"]) if pd.notna(r["height"]) else 0
            ok_h = (w >= min_w_h) and (h >= min_h_h)
            ok_v = (w >= min_w_v) and (h >= min_h_v)
            if not (ok_h or ok_v):
                continue
            cap_h, cap_v = _cap_overlap_pairs(w, h, window=window, stride=stride, margin=margin)
            cap_total = (cap_h if ok_h else 0) + (cap_v if ok_v else 0)
            if cap_total <= 0:
                continue
            rows.append(
                {
                    "roi_id": r["roi_id"],
                    "split": r.get("split_new", ""),
                    "class_dir": r.get("class_dir", ""),
                    "width": w,
                    "height": h,
                    "ok_horizontal": bool(ok_h),
                    "ok_vertical": bool(ok_v),
                    "cap_horizontal_pairs": int(cap_h if ok_h else 0),
                    "cap_vertical_pairs": int(cap_v if ok_v else 0),
                    "cap_pairs_total": int(cap_total),
                    "link_path": _pick_roi_path(r),
                }
            )
        kind: TaskKind = "overlap"
    else:
        sizes = [int(x) for x in raw.get("sizes", [500, 1000, 2000])]
        if 1000 not in sizes:
            raise ValueError("multiscale sizes must include 1000")
        max_size = int(max(sizes))
        margin = int(raw.get("margin", 50))
        min_w = int(raw.get("min_w", max_size))
        min_h = int(raw.get("min_h", max_size))
        for r in df.to_dict(orient="records"):
            w = int(r["width"]) if pd.notna(r["width"]) else 0
            h = int(r["height"]) if pd.notna(r["height"]) else 0
            if w < min_w or h < min_h:
                continue
            cap = _cap_multiscale(w, h, size=max_size, margin=margin)
            if cap <= 0:
                continue
            rows.append(
                {
                    "roi_id": r["roi_id"],
                    "split": r.get("split_new", ""),
                    "class_dir": r.get("class_dir", ""),
                    "width": w,
                    "height": h,
                    "cap_anchors": int(cap),
                    "link_path": _pick_roi_path(r),
                }
            )
        kind = "multiscale"

    out_csv = dirs.meta / "roi_eligible.csv"
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    write_json(
        dirs.meta / "roi_eligible_summary.json",
        {
            "task_name": task_name,
            "kind": kind,
            "n_eligible_roi": int(len(out_df)),
            "out_csv": str(out_csv),
        },
    )
    return out_csv


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Compute eligible ROI list + per-ROI capacity")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

