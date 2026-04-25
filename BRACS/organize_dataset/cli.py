"""CLI entry: python -m Code.BRACS.organize_dataset.cli -c CONFIG [--stage STAGE]

Stages:
  organize  -- scan BRACS WSI/RoI, do 15%-val re-split, build symlink tree + manifests.
  tile      -- cut every routed RoI into 1000x1000 physical PNG patches.
  all       -- organize, then tile (default).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from . import build_organized as org
from . import tile_roi as til
from . import tile_roi_strict as til_strict


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="BRACS organize + RoI tiling pipeline")
    p.add_argument("--config", "-c", type=str, required=True)
    p.add_argument(
        "--stage", "-s", type=str, default="all",
        choices=["organize", "tile", "tile_strict", "all"],
        help=(
            "organize     = build symlink tree + manifests; "
            "tile         = lenient tiler (overlap + tissue filter); "
            "tile_strict  = strict non-overlap, top-left anchored, no filter; "
            "all          = organize + tile_strict."
        ),
    )
    args = p.parse_args(argv)
    cfg_path = Path(args.config)

    if args.stage in ("organize", "all"):
        org.run(cfg_path)
    if args.stage == "tile":
        til.run(cfg_path)
    if args.stage in ("tile_strict", "all"):
        til_strict.run(cfg_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
