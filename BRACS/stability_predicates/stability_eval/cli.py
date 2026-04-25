from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from . import aggregate_report, compute_metrics, edge_error, edge_plot, edge_stats, match_pairs, qualitative_examples


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="BRACS stability evaluation (match/metrics/report)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("match", help="match cells across paired windows")
    p_m.add_argument("-c", "--config", type=str, required=True)

    p_c = sub.add_parser("metrics", help="compute per-cell/per-pair metrics")
    p_c.add_argument("-c", "--config", type=str, required=True)

    p_r = sub.add_parser("report", help="aggregate table and figures")
    p_r.add_argument("-c", "--config", type=str, required=True)

    p_q = sub.add_parser("qualitative", help="generate qualitative example figures")
    p_q.add_argument("-c", "--config", type=str, required=True)

    p_e = sub.add_parser("edge", help="edge-distance join + bin summary")
    p_e.add_argument("-c", "--config", type=str, required=True)

    p_ep = sub.add_parser("edge_plot", help="edge-distance plots (bin/trend/heatmap)")
    p_ep.add_argument("-c", "--config", type=str, required=True)

    p_es = sub.add_parser("edge_stats", help="edge vs center effect size summary")
    p_es.add_argument("-c", "--config", type=str, required=True)

    args = p.parse_args(argv)
    cfg = Path(args.config).resolve()
    if args.cmd == "match":
        match_pairs.run(cfg)
        return 0
    if args.cmd == "metrics":
        compute_metrics.run(cfg)
        return 0
    if args.cmd == "report":
        aggregate_report.run(cfg)
        return 0
    if args.cmd == "qualitative":
        qualitative_examples.run(cfg)
        return 0
    if args.cmd == "edge":
        edge_error.run(cfg)
        return 0
    if args.cmd == "edge_plot":
        edge_plot.run(cfg)
        return 0
    if args.cmd == "edge_stats":
        edge_stats.run(cfg)
        return 0
    raise RuntimeError(f"unknown cmd={args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())

