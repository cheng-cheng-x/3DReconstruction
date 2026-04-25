"""BRACS N:C analysis CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="BRACS analysis: N:C ratio from elc predicates")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_compute = sub.add_parser("compute", help="compute per-nucleus N:C tables (sharded)")
    p_compute.add_argument("--config", "-c", type=str, required=True)

    p_merge = sub.add_parser("merge", help="merge shard tables + write summaries")
    p_merge.add_argument("--config", "-c", type=str, required=True)
    p_merge.add_argument("--run-id", type=str, default="")

    p_plot = sub.add_parser("plot", help="make box/violin plots from merged table")
    p_plot.add_argument("--config", "-c", type=str, required=True)

    p_all = sub.add_parser("all", help="compute -> merge -> plot")
    p_all.add_argument("--config", "-c", type=str, required=True)

    args = p.parse_args(argv)

    if args.cmd in {"compute", "merge", "plot", "all"}:
        # Deferred imports keep CLI responsive and make it easier
        # to use subcommands independently.
        from . import runner, merge, plot

    if args.cmd == "compute":
        return runner.main(["--config", str(Path(args.config))])
    if args.cmd == "merge":
        extra = ["--config", str(Path(args.config))]
        if getattr(args, "run_id", None):
            extra += ["--run-id", str(args.run_id)]
        return merge.main(extra)
    if args.cmd == "plot":
        return plot.main(["--config", str(Path(args.config))])
    if args.cmd == "all":
        rc = runner.main(["--config", str(Path(args.config))])
        if rc != 0:
            return rc
        rc = merge.main(["--config", str(Path(args.config))])
        if rc != 0:
            return rc
        return plot.main(["--config", str(Path(args.config))])
    raise RuntimeError(f"unknown cmd={args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())

