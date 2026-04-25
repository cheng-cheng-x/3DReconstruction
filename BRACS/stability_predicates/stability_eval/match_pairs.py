from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .io import ensure_cols, load_yaml, resolve_latest_run_file, write_json


@dataclass
class MatchCfg:
    out_root: Path
    graph_index_parquet: Path
    windows_manifest_parquet: Path
    output_dir: Optional[Path] = None
    comparisons: Optional[List[str]] = None
    inset_px: int = 5
    tol_center_px: float = 5.0
    tol_area_rel: float = 0.30
    num_workers: int = 16


def _load_cfg(cfg_path: Path) -> MatchCfg:
    raw = load_yaml(cfg_path)
    g = raw.get("stability_match", raw) or {}
    out_root = Path(g["out_root"]).expanduser().resolve()
    output_dir = g.get("output_dir", None)
    output_dir_p = Path(str(output_dir)).expanduser().resolve() if output_dir else None
    comps = g.get("comparisons", None)
    if comps is not None:
        comps = [str(x) for x in comps]

    graph_index = Path(str(g["graph_index_parquet"])).expanduser().resolve()
    if "<RUN_ID>" in str(graph_index):
        base = out_root / "meta" / "build_graph_windows"
        graph_index = resolve_latest_run_file(base_dir=base, filename="graph_windows_index_all.parquet")

    windows_manifest = Path(str(g.get("windows_manifest_parquet", out_root / "meta" / "windows_manifest.parquet"))).expanduser().resolve()
    if not windows_manifest.is_file():
        windows_manifest = out_root / "meta" / "windows_manifest.parquet"
    return MatchCfg(
        out_root=out_root,
        graph_index_parquet=graph_index,
        windows_manifest_parquet=windows_manifest,
        output_dir=output_dir_p,
        comparisons=comps,
        inset_px=int(g.get("inset_px", 5)),
        tol_center_px=float(g.get("tol_center_px", 5.0)),
        tol_area_rel=float(g.get("tol_area_rel", 0.30)),
        num_workers=int(g.get("num_workers", 16)),
    )


def _window_rect(row: Dict[str, Any]) -> Tuple[int, int, int, int]:
    r0 = int(row["row"])
    c0 = int(row["col"])
    sz = int(row["size"])
    return (r0, c0, r0 + sz, c0 + sz)


def _rect_intersect(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Optional[Tuple[int, int, int, int]]:
    r0 = max(a[0], b[0])
    c0 = max(a[1], b[1])
    r1 = min(a[2], b[2])
    c1 = min(a[3], b[3])
    if r1 <= r0 or c1 <= c0:
        return None
    return (r0, c0, r1, c1)


def _rect_inset(r: Tuple[int, int, int, int], inset: int) -> Optional[Tuple[int, int, int, int]]:
    r0, c0, r1, c1 = r
    r0 += int(inset)
    c0 += int(inset)
    r1 -= int(inset)
    c1 -= int(inset)
    if r1 <= r0 or c1 <= c0:
        return None
    return (r0, c0, r1, c1)


def _in_rect(xy_abs: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
    r0, c0, r1, c1 = rect
    x = xy_abs[:, 0]
    y = xy_abs[:, 1]
    return (x >= c0) & (x < c1) & (y >= r0) & (y < r1)


def _mutual_nn_pairs(xy_a: np.ndarray, xy_b: np.ndarray, *, tol: float) -> List[Tuple[int, int, float]]:
    """Return mutual nearest neighbor pairs with distance <= tol."""
    if xy_a.size == 0 or xy_b.size == 0:
        return []
    # brute force is OK here: per-overlap region is usually at most a few thousand nodes
    # dist2: [na, nb]
    da = xy_a[:, None, :] - xy_b[None, :, :]
    dist2 = np.sum(da * da, axis=2)
    nn_b = np.argmin(dist2, axis=1)  # for each a, best b
    nn_a = np.argmin(dist2, axis=0)  # for each b, best a
    pairs: List[Tuple[int, int, float]] = []
    tol2 = float(tol) * float(tol)
    for i_a, i_b in enumerate(nn_b.tolist()):
        if int(nn_a[int(i_b)]) != int(i_a):
            continue
        d2 = float(dist2[int(i_a), int(i_b)])
        if d2 <= tol2:
            pairs.append((int(i_a), int(i_b), math.sqrt(d2)))
    return pairs


def _match_one_pair(
    *,
    pair_key: str,
    kind: str,
    win_a: Dict[str, Any],
    win_b: Dict[str, Any],
    graph_a: Dict[str, Any],
    graph_b: Dict[str, Any],
    inset_px: int,
    tol_center_px: float,
    tol_area_rel: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rect_a = _window_rect(win_a)
    rect_b = _window_rect(win_b)
    inter = _rect_intersect(rect_a, rect_b)
    if inter is None:
        return [], {"pair_key": pair_key, "kind": kind, "n_A_in_O": 0, "n_B_in_O": 0, "n_matched": 0, "mr": 0.0, "note": "no_overlap"}
    inter = _rect_inset(inter, inset_px)
    if inter is None:
        return [], {"pair_key": pair_key, "kind": kind, "n_A_in_O": 0, "n_B_in_O": 0, "n_matched": 0, "mr": 0.0, "note": "overlap_too_small_after_inset"}

    # abs coords
    xy_a = graph_a["xy"].astype(np.float32)
    xy_b = graph_b["xy"].astype(np.float32)
    xy_a_abs = xy_a.copy()
    xy_b_abs = xy_b.copy()
    xy_a_abs[:, 0] += float(win_a["col"])
    xy_a_abs[:, 1] += float(win_a["row"])
    xy_b_abs[:, 0] += float(win_b["col"])
    xy_b_abs[:, 1] += float(win_b["row"])

    keep_a = _in_rect(xy_a_abs, inter)
    keep_b = _in_rect(xy_b_abs, inter)
    idx_a = np.where(keep_a)[0].astype(np.int32)
    idx_b = np.where(keep_b)[0].astype(np.int32)
    n_a = int(idx_a.shape[0])
    n_b = int(idx_b.shape[0])
    if n_a == 0 or n_b == 0:
        return [], {"pair_key": pair_key, "kind": kind, "n_A_in_O": n_a, "n_B_in_O": n_b, "n_matched": 0, "mr": 0.0, "note": "empty_in_overlap"}

    sub_a = xy_a_abs[idx_a]
    sub_b = xy_b_abs[idx_b]
    pairs = _mutual_nn_pairs(sub_a, sub_b, tol=tol_center_px)

    area_a = graph_a["mask_area"].astype(np.float32)
    area_b = graph_b["mask_area"].astype(np.float32)

    out_rows: List[Dict[str, Any]] = []
    for ia_local, ib_local, dist in pairs:
        na = int(idx_a[int(ia_local)])
        nb = int(idx_b[int(ib_local)])
        aa = float(area_a[na])
        ab = float(area_b[nb])
        rel = abs(aa - ab) / max((aa + ab) / 2.0, 1e-6)
        if rel > float(tol_area_rel):
            continue
        out_rows.append(
            {
                "pair_key": pair_key,
                "kind": kind,
                "window_id_A": str(win_a["window_id"]),
                "window_id_B": str(win_b["window_id"]),
                "size_A": int(win_a["size"]),
                "size_B": int(win_b["size"]),
                "roi_id": str(win_a["roi_id"]),
                "split": str(win_a["split"]),
                "class_dir": str(win_a["class_dir"]),
                "node_idx_A": int(na),
                "node_idx_B": int(nb),
                "abs_x": float(xy_a_abs[na, 0]),
                "abs_y": float(xy_a_abs[na, 1]),
                "center_dist": float(dist),
                "area_A": float(aa),
                "area_B": float(ab),
                "area_rel_diff": float(rel),
                "O_r0": int(inter[0]),
                "O_c0": int(inter[1]),
                "O_r1": int(inter[2]),
                "O_c1": int(inter[3]),
                "n_A_in_O": int(n_a),
                "n_B_in_O": int(n_b),
            }
        )

    n_matched = int(len(out_rows))
    mr = float(n_matched) / float(max(n_a, n_b))
    pair_summary = {
        "pair_key": pair_key,
        "kind": kind,
        "window_id_A": str(win_a["window_id"]),
        "window_id_B": str(win_b["window_id"]),
        "size_A": int(win_a["size"]),
        "size_B": int(win_b["size"]),
        "roi_id": str(win_a["roi_id"]),
        "split": str(win_a["split"]),
        "class_dir": str(win_a["class_dir"]),
        "n_A_in_O": int(n_a),
        "n_B_in_O": int(n_b),
        "n_matched": int(n_matched),
        "mr": float(mr),
        "note": "",
    }
    return out_rows, pair_summary


def _load_graph_sample(path: Path) -> Dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    return {"xy": z["xy"].astype(np.float32), "mask_area": z["mask_area"].astype(np.float32)}


def _worker_match_one(args):
    pair_key, kind, win_a, win_b, inset_px, tol_center_px, tol_area_rel = args
    ga = _load_graph_sample(Path(str(win_a["sample_path"])).resolve())
    gb = _load_graph_sample(Path(str(win_b["sample_path"])).resolve())
    return _match_one_pair(
        pair_key=str(pair_key),
        kind=str(kind),
        win_a=win_a,
        win_b=win_b,
        graph_a=ga,
        graph_b=gb,
        inset_px=int(inset_px),
        tol_center_px=float(tol_center_px),
        tol_area_rel=float(tol_area_rel),
    )


def _pair_tasks(wdf: pd.DataFrame) -> Iterable[Tuple[str, str, Dict[str, Any], Dict[str, Any]]]:
    # overlap: pair_id has exactly two windows
    if "pair_id" in wdf.columns and wdf["pair_id"].notna().any():
        for pid, g in wdf.groupby("pair_id"):
            gg = g.sort_values(["row", "col"]).to_dict(orient="records")
            if len(gg) != 2:
                continue
            yield (str(pid), "overlap", gg[0], gg[1])
        return
    # multiscale: anchor_id, compare 500 vs 1000, 2000 vs 1000
    if "anchor_id" in wdf.columns and wdf["anchor_id"].notna().any():
        for aid, g in wdf.groupby("anchor_id"):
            gg = {int(r["size"]): r for r in g.to_dict(orient="records")}
            if 1000 not in gg:
                continue
            for sz in [500, 2000]:
                if sz in gg:
                    yield (f"{aid}__{sz}vs1000", "multiscale", gg[sz], gg[1000])
        return
    raise ValueError("cannot infer pairing: windows_manifest lacks pair_id/anchor_id")


def run(cfg_path: Path) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    out_root = cfg.out_root
    eval_dir = cfg.output_dir if cfg.output_dir is not None else (out_root / "Evaluation")
    eval_dir.mkdir(parents=True, exist_ok=True)

    gdf = pd.read_parquet(cfg.graph_index_parquet)
    ensure_cols(gdf, ["window_id", "sample_path", "split", "class_dir", "roi_id"], name="graph_index")
    gdf = gdf.copy()
    gdf["window_id"] = gdf["window_id"].astype(str)
    gdf["sample_path"] = gdf["sample_path"].astype(str)

    wdf = pd.read_parquet(cfg.windows_manifest_parquet)
    ensure_cols(wdf, ["window_id", "row", "col", "size", "split", "class_dir", "roi_id"], name="windows_manifest")
    wdf = wdf.copy()
    wdf["window_id"] = wdf["window_id"].astype(str)

    # attach sample_path
    wdf = wdf.merge(gdf[["window_id", "sample_path"]], on="window_id", how="left", validate="one_to_one")
    n_missing = int(wdf["sample_path"].isna().sum())
    if n_missing > 0:
        # Build-graph can legitimately fail on some windows (e.g. no_foreground).
        # For stability, we drop those windows and any pairs/anchors that rely on them.
        wdf = wdf[wdf["sample_path"].notna()].reset_index(drop=True)

    tasks = list(_pair_tasks(wdf))
    if cfg.comparisons:
        allowed = set(str(x) for x in cfg.comparisons)
        def _comp_of(t):
            _pair_key, kind, wa, wb = t
            if str(kind) == "overlap":
                return "overlap-1000"
            return f"{int(wa['size'])}vs{int(wb['size'])}"
        tasks = [t for t in tasks if _comp_of(t) in allowed]
    t0 = time.perf_counter()

    from concurrent.futures import ProcessPoolExecutor, as_completed

    all_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=int(cfg.num_workers)) as ex:
        futs = [
            ex.submit(
                _worker_match_one,
                (t[0], t[1], t[2], t[3], int(cfg.inset_px), float(cfg.tol_center_px), float(cfg.tol_area_rel)),
            )
            for t in tasks
        ]
        for fut in as_completed(futs):
            rows, summ = fut.result()
            all_rows.extend(rows)
            pair_rows.append(summ)

    elapsed = time.perf_counter() - t0
    matches_pq = eval_dir / "matches.parquet"
    pairs_pq = eval_dir / "pair_match_summary.parquet"
    pd.DataFrame(all_rows).to_parquet(matches_pq, index=False)
    pd.DataFrame(pair_rows).to_parquet(pairs_pq, index=False)

    summary = {
        "out_root": str(out_root),
        "graph_index_parquet": str(cfg.graph_index_parquet),
        "windows_manifest_parquet": str(cfg.windows_manifest_parquet),
        "n_pairs": int(len(tasks)),
        "n_matches": int(len(all_rows)),
        "elapsed_s": round(float(elapsed), 3),
        "matches_parquet": str(matches_pq),
        "pair_summary_parquet": str(pairs_pq),
        "match": {
            "inset_px": int(cfg.inset_px),
            "tol_center_px": float(cfg.tol_center_px),
            "tol_area_rel": float(cfg.tol_area_rel),
        },
        "n_windows_dropped_missing_graph": int(n_missing),
    }
    write_json(eval_dir / "match_summary.json", summary)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Match cells across paired windows (overlap/multiscale)")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

