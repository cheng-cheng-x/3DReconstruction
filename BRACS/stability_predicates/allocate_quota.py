from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .io_utils import Dirs, load_config, write_json


@dataclass
class QuotaCfg:
    out_root: Path
    budget_patches: int


def _budget_units(raw: Dict[str, Any]) -> Tuple[str, int]:
    """Return (unit_name, n_units_to_sample).

    - overlap: unit = pairs, each unit -> 2 windows (patches)
    - multiscale: unit = anchors, each unit -> len(sizes) windows (patches)
    """
    if "stride" in raw and "window_size" in raw:
        n_pairs = max(1, int(raw["budget_patches"]) // 2)
        return "pairs", n_pairs
    if "sizes" in raw:
        sizes = [int(x) for x in raw.get("sizes", [500, 1000, 2000])]
        n_anchor = max(1, int(raw["budget_patches"]) // max(1, len(sizes)))
        return "anchors", n_anchor
    raise ValueError("cannot infer task kind for quota")


def run(cfg_path: Path) -> Path:
    raw = load_config(cfg_path)
    out_root = Path(raw["out_root"])
    dirs = Dirs.make(out_root)

    eligible_csv = dirs.meta / "roi_eligible.csv"
    if not eligible_csv.is_file():
        raise FileNotFoundError(f"missing eligible list: {eligible_csv} (run roi_eligibility first)")

    df = pd.read_csv(eligible_csv)
    if df.empty:
        raise RuntimeError("no eligible ROI found")

    unit_name, n_units = _budget_units(raw)
    # capacity column name differs by task
    if unit_name == "pairs":
        cap_col = "cap_pairs_total"
    else:
        cap_col = "cap_anchors"

    if cap_col not in df.columns:
        raise ValueError(f"eligible csv missing {cap_col}")

    # group by split × class_dir for stratified allocation
    df["split"] = df["split"].astype(str)
    df["class_dir"] = df["class_dir"].astype(str)
    df[cap_col] = df[cap_col].astype(int)
    df = df[df[cap_col] > 0].reset_index(drop=True)

    groups = list(df.groupby(["split", "class_dir"], dropna=False))
    if not groups:
        raise RuntimeError("no eligible ROI after filtering cap>0")

    # allocate target units per group proportional to number of ROIs (simple)
    total_rois = int(len(df))
    group_targets: Dict[Tuple[str, str], int] = {}
    allocated = 0
    for (sp, cd), gdf in groups:
        tgt = max(1, int(round(n_units * (len(gdf) / total_rois))))
        group_targets[(sp, cd)] = tgt
        allocated += tgt
    # adjust to exact n_units
    # If too many, subtract from largest groups; if too few, add to largest groups.
    keys_sorted = sorted(group_targets.keys(), key=lambda k: group_targets[k], reverse=True)
    while allocated > n_units and keys_sorted:
        for k in keys_sorted:
            if allocated <= n_units:
                break
            if group_targets[k] > 1:
                group_targets[k] -= 1
                allocated -= 1
    while allocated < n_units and keys_sorted:
        for k in keys_sorted:
            if allocated >= n_units:
                break
            group_targets[k] += 1
            allocated += 1

    rows: List[Dict[str, Any]] = []
    # Proper allocation: within each group, allocate exactly tgt units across ROIs, respecting cap.
    for (sp, cd), gdf in groups:
        tgt = int(group_targets[(sp, cd)])
        if tgt <= 0:
            continue
        rois = gdf.sort_values("roi_id").reset_index(drop=True)
        caps = rois[cap_col].astype(int).tolist()
        ids = rois["roi_id"].astype(str).tolist()
        links = rois.get("link_path", pd.Series([""] * len(rois))).astype(str).tolist()

        # Start with zero for all ROIs in this group.
        alloc = [0 for _ in ids]

        # Pass 1: give 1 unit to as many ROIs as possible (promote diversity)
        remaining = tgt
        for i in range(len(ids)):
            if remaining <= 0:
                break
            if caps[i] <= 0:
                continue
            alloc[i] = 1
            remaining -= 1

        # Pass 2: round-robin add remaining units while capacity remains (cap at 3 by default)
        # This keeps q small and avoids oversampling a few huge ROIs.
        max_per_roi = 3
        made_progress = True
        while remaining > 0 and made_progress:
            made_progress = False
            for i in range(len(ids)):
                if remaining <= 0:
                    break
                if caps[i] <= alloc[i]:
                    continue
                if alloc[i] >= max_per_roi:
                    continue
                alloc[i] += 1
                remaining -= 1
                made_progress = True

        # Materialize rows
        for i in range(len(ids)):
            if alloc[i] <= 0:
                continue
            rows.append(
                {
                    "roi_id": ids[i],
                    "split": sp,
                    "class_dir": cd,
                    "units_to_sample": int(alloc[i]),
                    "cap_units": int(caps[i]),
                    "link_path": str(links[i]) if str(links[i]).lower() != "nan" else "",
                }
            )

    quota_df = pd.DataFrame(rows)
    if quota_df.empty:
        raise RuntimeError("quota allocation produced empty table")
    out_csv = dirs.meta / "roi_quota.csv"
    quota_df.to_csv(out_csv, index=False)
    write_json(
        dirs.meta / "roi_quota_summary.json",
        {
            "unit": unit_name,
            "target_units": int(n_units),
            "allocated_units": int(quota_df["units_to_sample"].sum()),
            "n_rois_with_quota": int(len(quota_df)),
            "out_csv": str(out_csv),
        },
    )
    return out_csv


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Allocate per-ROI sampling quotas")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

