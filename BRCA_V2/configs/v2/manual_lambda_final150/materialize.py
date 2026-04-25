#!/usr/bin/env python3
"""Emit per-variant YAMLs for fixed-lambda full runs (150 epochs) from the BRCA zspread_equal template."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

# (run_suffix, description, loss dict — lambda_contain3d always 1)
VARIANTS: List[Tuple[str, str, Dict[str, float]]] = [
    (
        "v01_optref",
        "Optuna-style float reference (first row)",
        {
            "lambda_contain3d": 1.0,
            "lambda_ncr": 0.008179499475211672,
            "lambda_iso": 0.23197848933532905,
            "lambda_grow": 0.13302916082178512,
            "lambda_sep": 0.007476312062252299,
            "lambda_shift": 0.0028016351587162596,
            "lambda_zrange": 0.002621087878265439,
            "lambda_zspread": 0.05756757051853189,
            "lambda_layer": 0.01256277350380703,
        },
    ),
    (
        "v02",
        "Table row 2",
        {
            "lambda_contain3d": 1.0,
            "lambda_ncr": 0.039126911,
            "lambda_iso": 0.364207387,
            "lambda_grow": 0.442239444,
            "lambda_sep": 0.023027311,
            "lambda_shift": 1.13e-05,
            "lambda_zrange": 0.002057439,
            "lambda_zspread": 0.079695984,
            "lambda_layer": 0.008139357,
        },
    ),
    (
        "v03",
        "Table row 3",
        {
            "lambda_contain3d": 1.0,
            "lambda_ncr": 0.032630699,
            "lambda_iso": 0.186881935,
            "lambda_grow": 0.15194254,
            "lambda_sep": 0.212586964,
            "lambda_shift": 5.40e-05,
            "lambda_zrange": 0.002223109,
            "lambda_zspread": 0.086122509,
            "lambda_layer": 0.149473484,
        },
    ),
    (
        "v04_round",
        "Rounded grid row",
        {
            "lambda_contain3d": 1.0,
            "lambda_ncr": 0.01,
            "lambda_iso": 0.25,
            "lambda_grow": 0.15,
            "lambda_sep": 0.2,
            "lambda_shift": 0.002,
            "lambda_zrange": 0.002,
            "lambda_zspread": 0.05,
            "lambda_layer": 0.01,
        },
    ),
    (
        "v05_rel48",
        "Trial-48 style large aux (as pasted)",
        {
            "lambda_contain3d": 1.0,
            "lambda_ncr": 0.395440313,
            "lambda_iso": 12.7601525,
            "lambda_grow": 6.009417051,
            "lambda_sep": 0.191618609,
            "lambda_shift": 0.001209318,
            "lambda_zrange": 0.613602769,
            "lambda_zspread": 0.504230763,
            "lambda_layer": 4.417378435,
        },
    ),
    (
        "v06",
        "Table row 6",
        {
            "lambda_contain3d": 1.0,
            "lambda_ncr": 0.026186008,
            "lambda_iso": 4.004012479,
            "lambda_grow": 4.144207356,
            "lambda_sep": 0.072327328,
            "lambda_shift": 0.000110476,
            "lambda_zrange": 0.008335224,
            "lambda_zspread": 0.019205715,
            "lambda_layer": 0.378602998,
        },
    ),
    (
        "v07",
        "Table row 7",
        {
            "lambda_contain3d": 1.0,
            "lambda_ncr": 0.073568514,
            "lambda_iso": 0.023587789,
            "lambda_grow": 0.611808715,
            "lambda_sep": 0.028763037,
            "lambda_shift": 0.000151612,
            "lambda_zrange": 0.027140663,
            "lambda_zspread": 0.015319909,
            "lambda_layer": 1.444553582,
        },
    ),
    (
        "v08_hi",
        "High iso/grow row",
        {
            "lambda_contain3d": 1.0,
            "lambda_ncr": 0.1,
            "lambda_iso": 4.0,
            "lambda_grow": 4.0,
            "lambda_sep": 0.1,
            "lambda_shift": 0.001,
            "lambda_zrange": 0.01,
            "lambda_zspread": 0.5,
            "lambda_layer": 1.0,
        },
    ),
]

GROUP_RUN_ID = "brca_elc_irg150_bundle_20260420"
GROUP_SUBDIR = "manual_lambda_final150_rerun"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-yaml",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "brca_elc_iso_radius_grow_4000p100ep_zspread_equal.yaml",
    )
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--group-run-id", type=str, default=GROUP_RUN_ID)
    ap.add_argument("--group-subdir", type=str, default=GROUP_SUBDIR)
    args = ap.parse_args()

    base = yaml.safe_load(args.base_yaml.read_text(encoding="utf-8"))
    manifest: Dict[str, Any] = {
        "base_yaml": str(args.base_yaml),
        "group_run_id": args.group_run_id,
        "group_subdir": args.group_subdir,
        "visualizations_summary_dir": f"{args.group_subdir}/Visualizations_NucleusCell_Summary",
        "variants": [],
    }

    for i, (suffix, desc, loss) in enumerate(VARIANTS, start=1):
        cfg = copy.deepcopy(base)
        z = cfg.setdefault("elc_iso_radius_grow", {})
        lcfg = z.setdefault("loss", {})
        tcfg = z.setdefault("train", {})
        for k, v in loss.items():
            lcfg[k] = float(v)
        tcfg["epochs_full"] = 150
        # Keep early_stopping untouched (use the template/original settings).
        z["output_workspace"] = f"{args.group_subdir}/train_runs/v{i:02d}_{suffix}"

        variant_id = f"v{i:02d}_{suffix}"
        out_path = args.out_dir / f"{args.group_run_id}_{variant_id}.yaml"
        out_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        manifest["variants"].append(
            {
                "variant_id": variant_id,
                "run_id": args.group_run_id,
                "workspace": z["output_workspace"],
                "config": str(out_path.name),
                "description": desc,
                "loss": loss,
            }
        )

    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    csv_lines = [
        "variant_id,run_id,workspace,lambda_contain3d,lambda_ncr,lambda_iso,lambda_grow,lambda_sep,lambda_shift,lambda_zrange,lambda_zspread,lambda_layer"
    ]
    for v in manifest["variants"]:
        loss = v["loss"]
        csv_lines.append(
            ",".join(
                [
                    v["variant_id"],
                    v["run_id"],
                    v["workspace"],
                    str(loss["lambda_contain3d"]),
                    str(loss["lambda_ncr"]),
                    str(loss["lambda_iso"]),
                    str(loss["lambda_grow"]),
                    str(loss["lambda_sep"]),
                    str(loss["lambda_shift"]),
                    str(loss["lambda_zrange"]),
                    str(loss["lambda_zspread"]),
                    str(loss["lambda_layer"]),
                ]
            )
        )
    (args.out_dir / "lambda_index.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    print(f"wrote {len(VARIANTS)} configs + manifest.json + lambda_index.csv under {args.out_dir}")


if __name__ == "__main__":
    main()
