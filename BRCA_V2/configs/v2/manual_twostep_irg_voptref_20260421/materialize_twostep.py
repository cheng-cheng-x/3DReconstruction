#!/usr/bin/env python3
"""Emit phase1 (no L_grow compute) and phase2 (full L_grow) YAMLs from the zspread_equal template."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict

import yaml

BASE_YAML = Path(__file__).resolve().parent.parent / "brca_elc_iso_radius_grow_4000p100ep_zspread_equal.yaml"
OUT_DIR = Path(__file__).resolve().parent

# Opt-ref lambdas (v01 row); phase1 uses lambda_grow=0 + compute_grow false.
SHARED: Dict[str, float] = {
    "lambda_contain3d": 1.0,
    "lambda_ncr": 0.008179499475211672,
    "lambda_iso": 0.23197848933532905,
    "lambda_sep": 0.007476312062252299,
    "lambda_shift": 0.0028016351587162596,
    "lambda_zrange": 0.002621087878265439,
    "lambda_zspread": 0.05756757051853189,
    "lambda_layer": 0.01256277350380703,
}
LAMBDA_GROW_FULL = 0.13302916082178512
WORKSPACE_ROOT = "manual_twostep_voptref_20260421"


def _apply_elc_block(cfg: Dict[str, Any], *, phase: str) -> None:
    z = cfg.setdefault("elc_iso_radius_grow", {})
    loss = z.setdefault("loss", {})
    train = z.setdefault("train", {})
    train["epochs_full"] = 150
    for k, v in SHARED.items():
        loss[k] = float(v)
    loss["pair_max_pairs"] = int(loss.get("pair_max_pairs", 1024))
    if phase == "phase1":
        loss["lambda_grow"] = 0.0
        loss["compute_grow"] = False
        z["output_workspace"] = f"{WORKSPACE_ROOT}/phase1/train"
    elif phase == "phase2":
        loss["lambda_grow"] = float(LAMBDA_GROW_FULL)
        loss["compute_grow"] = True
        z["output_workspace"] = f"{WORKSPACE_ROOT}/phase2/train"
    else:
        raise ValueError(phase)
    # ReduceLROnPlateau: longer patience before dropping lr (default template uses 3).
    z.setdefault("scheduler", {})["patience"] = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-yaml", type=Path, default=BASE_YAML)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    manifest: Dict[str, Any] = {
        "base_yaml": str(args.base_yaml),
        "workspace_root": WORKSPACE_ROOT,
        "shared_lambdas": SHARED,
        "lambda_grow_phase2": LAMBDA_GROW_FULL,
        "phases": [],
    }

    for phase, fname in (("phase1", "phase1_no_grow.yaml"), ("phase2", "phase2_with_grow.yaml")):
        cfg = copy.deepcopy(yaml.safe_load(args.base_yaml.read_text(encoding="utf-8")))
        _apply_elc_block(cfg, phase=phase)
        out_path = args.out_dir / fname
        out_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        z = cfg["elc_iso_radius_grow"]
        manifest["phases"].append(
            {
                "phase": phase,
                "config": fname,
                "output_workspace": z["output_workspace"],
                "loss": {k: z["loss"].get(k) for k in list(SHARED.keys()) + ["lambda_grow", "compute_grow", "pair_max_pairs"]},
            }
        )

    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out_dir / 'phase1_no_grow.yaml'}, {args.out_dir / 'phase2_with_grow.yaml'}, manifest.json")


if __name__ == "__main__":
    main()
