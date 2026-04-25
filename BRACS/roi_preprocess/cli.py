"""BRACS RoI preprocessing CLI (tiles-first variant)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from . import cellpose_tiles
from . import build_graph_tiles
from . import merge_graph_index
from . import smoke_forward_tiles
from . import predict_tiles_raw
from . import merge_pred_index


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="BRACS RoI preprocessing (tiles-first)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_cp = sub.add_parser("cellpose_tiles", help="run Cellpose on 1000x1000 strict tiles")
    p_cp.add_argument("--config", "-c", type=str, required=True)
    p_cp.add_argument("--shard-idx", type=int, required=True)
    p_cp.add_argument("--num-shards", type=int, required=True)

    p_bg = sub.add_parser("build_graph_tiles", help="mask .npy -> elc .npz (per tile)")
    p_bg.add_argument("--config", "-c", type=str, required=True)
    p_bg.add_argument("--shard-idx", type=int, required=True)
    p_bg.add_argument("--num-shards", type=int, required=True)
    p_bg.add_argument(
        "--log-run-id", type=str, default="",
        help="日志与 meta 子目录名；也可设环境变量 BRACS_BUILD_GRAPH_LOG_RUN_ID",
    )

    p_mg = sub.add_parser("merge_graph_index", help="merge graph_tiles_index_shard* -> roi_index_*.parquet")
    p_mg.add_argument("--config", "-c", type=str, required=True)
    p_mg.add_argument("--num-shards", type=int, default=24)
    p_mg.add_argument("--log-run-id", type=str, default="")

    p_sm = sub.add_parser("smoke_forward_tiles", help="sample .npz + elc checkpoint forward smoke")
    p_sm.add_argument("--index-parquet", type=str, required=True)
    p_sm.add_argument("--ckpt", type=str, required=True)
    p_sm.add_argument("--out-json", type=str, required=True)
    p_sm.add_argument("--n-samples", type=int, default=10)
    p_sm.add_argument("--seed", type=int, default=42)
    p_sm.add_argument("--min-nodes", type=int, default=2)

    p_pr = sub.add_parser("predict_tiles_raw", help="elc_iso_radius_grow raw head prediction (tile-level)")
    p_pr.add_argument("--config", "-c", type=str, required=True)
    p_pr.add_argument("--shard-idx", type=int, required=True)
    p_pr.add_argument("--num-shards", type=int, required=True)
    p_pr.add_argument("--log-run-id", type=str, default="")

    p_pm = sub.add_parser("merge_pred_index", help="merge pred_index_shard* -> pred_index_all + run_manifest")
    p_pm.add_argument("--config", "-c", type=str, required=True)
    p_pm.add_argument("--run-id", type=str, required=True)
    p_pm.add_argument("--num-shards", type=int, default=6)

    args = p.parse_args(argv)

    if args.cmd == "cellpose_tiles":
        return cellpose_tiles.main(
            [
                "--config",
                str(Path(args.config)),
                "--shard-idx",
                str(int(args.shard_idx)),
                "--num-shards",
                str(int(args.num_shards)),
            ]
        )
    if args.cmd == "build_graph_tiles":
        extra = [
            "--config",
            str(Path(args.config)),
            "--shard-idx",
            str(int(args.shard_idx)),
            "--num-shards",
            str(int(args.num_shards)),
        ]
        if getattr(args, "log_run_id", None):
            extra += ["--log-run-id", str(args.log_run_id)]
        return build_graph_tiles.main(extra)
    if args.cmd == "merge_graph_index":
        extra = [
            "--config", str(Path(args.config)),
            "--num-shards", str(int(args.num_shards)),
            "--log-run-id", str(getattr(args, "log_run_id", "") or ""),
        ]
        return merge_graph_index.main(extra)
    if args.cmd == "smoke_forward_tiles":
        return smoke_forward_tiles.main(
            [
                "--index-parquet",
                str(Path(args.index_parquet)),
                "--ckpt",
                str(Path(args.ckpt)),
                "--out-json",
                str(Path(args.out_json)),
                "--n-samples",
                str(int(args.n_samples)),
                "--seed",
                str(int(args.seed)),
                "--min-nodes",
                str(int(args.min_nodes)),
            ]
        )
    if args.cmd == "predict_tiles_raw":
        extra = [
            "--config",
            str(Path(args.config)),
            "--shard-idx",
            str(int(args.shard_idx)),
            "--num-shards",
            str(int(args.num_shards)),
        ]
        if getattr(args, "log_run_id", None):
            extra += ["--log-run-id", str(args.log_run_id)]
        return predict_tiles_raw.main(extra)
    if args.cmd == "merge_pred_index":
        return merge_pred_index.main(
            [
                "--config",
                str(Path(args.config)),
                "--run-id",
                str(args.run_id),
                "--num-shards",
                str(int(args.num_shards)),
            ]
        )
    raise RuntimeError(f"unknown cmd={args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())

