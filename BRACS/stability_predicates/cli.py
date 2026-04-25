from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from . import (
    roi_eligibility,
    allocate_quota,
    sample_windows,
    tile_windows,
    cellpose_windows,
    build_graph_windows,
    predict_windows,
)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="BRACS stability predicates pipeline (until graph samples)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_el = sub.add_parser("roi_eligibility", help="compute eligible ROI list + per-ROI capacity")
    p_el.add_argument("-c", "--config", type=str, required=True)

    p_q = sub.add_parser("allocate_quota", help="allocate per-ROI quotas from eligible ROI list")
    p_q.add_argument("-c", "--config", type=str, required=True)

    p_sw = sub.add_parser("sample_windows", help="sample windows according to ROI quotas")
    p_sw.add_argument("-c", "--config", type=str, required=True)

    p_tw = sub.add_parser("tile_windows", help="crop window PNGs from RoI sources")
    p_tw.add_argument("-c", "--config", type=str, required=True)

    p_cp = sub.add_parser("cellpose_windows", help="run Cellpose on window tiles (sharded)")
    p_cp.add_argument("-c", "--config", type=str, required=True)
    p_cp.add_argument("--shard-idx", type=int, required=True)
    p_cp.add_argument("--num-shards", type=int, required=True)

    p_bg = sub.add_parser("build_graph_windows", help="build graph samples from window masks (sharded)")
    p_bg.add_argument("-c", "--config", type=str, required=True)
    p_bg.add_argument("--shard-idx", type=int, required=True)
    p_bg.add_argument("--num-shards", type=int, required=True)
    p_bg.add_argument("--log-run-id", type=str, default="")

    p_pred = sub.add_parser("predict_windows", help="run model prediction on window graph samples (sharded)")
    p_pred.add_argument("-c", "--config", type=str, required=True)
    p_pred.add_argument("--shard-idx", type=int, required=True)
    p_pred.add_argument("--num-shards", type=int, required=True)
    p_pred.add_argument("--log-run-id", type=str, default="")

    args = p.parse_args(argv)

    if args.cmd == "roi_eligibility":
        roi_eligibility.run(Path(args.config).resolve())
        return 0
    if args.cmd == "allocate_quota":
        allocate_quota.run(Path(args.config).resolve())
        return 0
    if args.cmd == "sample_windows":
        sample_windows.run(Path(args.config).resolve())
        return 0
    if args.cmd == "tile_windows":
        tile_windows.run(Path(args.config).resolve())
        return 0
    if args.cmd == "cellpose_windows":
        cellpose_windows.run(
            Path(args.config).resolve(),
            shard_idx=int(args.shard_idx),
            num_shards=int(args.num_shards),
        )
        return 0
    if args.cmd == "build_graph_windows":
        build_graph_windows.run(
            Path(args.config).resolve(),
            shard_idx=int(args.shard_idx),
            num_shards=int(args.num_shards),
            log_run_id=str(args.log_run_id) if str(args.log_run_id).strip() else None,
        )
        return 0
    if args.cmd == "predict_windows":
        predict_windows.run(
            Path(args.config).resolve(),
            shard_idx=int(args.shard_idx),
            num_shards=int(args.num_shards),
            log_run_id=str(args.log_run_id) if str(args.log_run_id).strip() else None,
        )
        return 0
    raise RuntimeError(f"unknown cmd={args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())

