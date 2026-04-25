"""CLI: featurize (GMM) | train | eval | all."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from .io_utils import Dirs, load_config, map_project_path, write_run_manifest


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="BRACS RoI classification — GMM-encoded features (f2d / f2d_dummy / all)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_feat = sub.add_parser("featurize", help="build roi_features_{f2d,f2d_dummy,all}.parquet (GMM)")
    p_feat.add_argument("--config", "-c", type=str, required=True)
    p_feat.add_argument("--workers", type=int, default=0, help="override num_workers (0 = use yaml)")

    for name in ("train", "eval"):
        px = sub.add_parser(name, help=f"run {name} stage")
        px.add_argument("--config", "-c", type=str, required=True)

    p_all = sub.add_parser("all", help="featurize_gmm -> train -> eval + run_manifest.json")
    p_all.add_argument("--config", "-c", type=str, required=True)
    p_all.add_argument("--workers", type=int, default=0)

    args = p.parse_args(argv)

    cfg_path = Path(args.config).resolve()

    if args.cmd == "featurize":
        from .featurize_gmm import run_featurize_gmm

        run_featurize_gmm(cfg_path, workers=int(args.workers or 0))
        return 0
    if args.cmd == "train":
        from .train import run_train

        run_train(cfg_path)
        return 0
    if args.cmd == "eval":
        from .eval import run_eval

        run_eval(cfg_path)
        return 0
    if args.cmd == "all":
        from .eval import run_eval
        from .featurize_gmm import run_featurize_gmm
        from .train import run_train

        w = int(args.workers or 0)
        m1 = run_featurize_gmm(cfg_path, workers=w)
        m2 = run_train(cfg_path)
        m3 = run_eval(cfg_path)
        raw = load_config(cfg_path)
        out_root = map_project_path(Path(raw["out_root"]).expanduser()).resolve()
        dirs = Dirs.make(out_root)
        write_run_manifest(
            dirs.meta / "run_manifest.json",
            {
                "pipeline": "downstream_roi_cls_gmm_v1",
                "config": str(cfg_path),
                "out_root": str(out_root),
                "stages": {"featurize_gmm": m1, "train": m2, "eval": m3},
            },
        )
        return 0
    raise RuntimeError(f"unknown cmd={args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
