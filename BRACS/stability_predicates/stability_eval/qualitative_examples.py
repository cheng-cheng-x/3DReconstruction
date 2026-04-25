from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from .io import ensure_cols, load_yaml, write_json


@dataclass
class QualCfg:
    out_root: Path
    output_dir: Optional[Path] = None
    n_examples: int = 5
    seed: int = 0
    inset_px: int = 5
    overlay_alpha: float = 0.5


def _load_cfg(cfg_path: Path) -> QualCfg:
    raw = load_yaml(cfg_path)
    # reuse out_root from any section; prefer stability_qualitative.out_root else stability_match.out_root
    if "stability_qualitative" in raw:
        g = raw["stability_qualitative"] or {}
        out_root = Path(g["out_root"]).expanduser().resolve()
        output_dir = g.get("output_dir", None)
        output_dir_p = Path(str(output_dir)).expanduser().resolve() if output_dir else None
        return QualCfg(
            out_root=out_root,
            output_dir=output_dir_p,
            n_examples=int(g.get("n_examples", 5)),
            seed=int(g.get("seed", 0)),
            inset_px=int(g.get("inset_px", 5)),
            overlay_alpha=float(g.get("overlay_alpha", 0.5)),
        )
    g = raw.get("stability_match", raw) or {}
    out_root = Path(g["out_root"]).expanduser().resolve()
    return QualCfg(out_root=out_root)


def _tile_path(out_root: Path, *, split: str, class_dir: str, roi_id: str, window_id: str) -> Path:
    return out_root / "Windows" / "tiles" / split / class_dir / roi_id / f"{window_id}.png"


def _mask_path(out_root: Path, *, split: str, class_dir: str, roi_id: str, window_id: str) -> Path:
    return out_root / "Cellpose" / "masks_npy" / split / class_dir / roi_id / f"{window_id}.npy"


def _load_img_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _load_mask(path: Path) -> np.ndarray:
    m = np.load(path, allow_pickle=False)
    if m.ndim != 2:
        m = np.squeeze(m)
    return np.asarray(m, dtype=np.int32)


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


def _paste_into(canvas: np.ndarray, img: np.ndarray, *, top: int, left: int) -> None:
    h, w = img.shape[:2]
    canvas[top : top + h, left : left + w] = img


def _blend(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    out = (1.0 - alpha) * a + alpha * b
    return np.clip(out, 0, 255).astype(np.uint8)


def _mask_to_rgb(mask: np.ndarray, color: Tuple[int, int, int]) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    fg = mask > 0
    out[fg, 0] = np.uint8(color[0])
    out[fg, 1] = np.uint8(color[1])
    out[fg, 2] = np.uint8(color[2])
    return out


def _mask_edge(mask: np.ndarray) -> np.ndarray:
    """Binary edge map for foreground mask (4-neighborhood)."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.ndim != 2:
        m = np.squeeze(m)
    # neighbor shifts
    up = np.zeros_like(m)
    up[1:, :] = m[:-1, :]
    dn = np.zeros_like(m)
    dn[:-1, :] = m[1:, :]
    lf = np.zeros_like(m)
    lf[:, 1:] = m[:, :-1]
    rt = np.zeros_like(m)
    rt[:, :-1] = m[:, 1:]
    edge = (m == 1) & ((up == 0) | (dn == 0) | (lf == 0) | (rt == 0))
    return edge


def _mask_edge_to_rgb(mask: np.ndarray, color: Tuple[int, int, int]) -> np.ndarray:
    e = _mask_edge(mask)
    out = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    out[e, 0] = np.uint8(color[0])
    out[e, 1] = np.uint8(color[1])
    out[e, 2] = np.uint8(color[2])
    return out


def _scatter_points(ax, pts_xy: np.ndarray, *, color: str, s: float = 6.0):
    if pts_xy.size == 0:
        return
    ax.scatter(pts_xy[:, 0], pts_xy[:, 1], s=s, c=color, marker="o", linewidths=0)


def _select_pairs(pair_df: pd.DataFrame, *, n: int, seed: int) -> pd.DataFrame:
    if pair_df.empty:
        return pair_df
    # prefer pairs with larger n_matched, break ties randomly
    rng = random.Random(int(seed))
    tmp = pair_df.copy()
    if "n_matched" in tmp.columns:
        tmp = tmp.sort_values(["n_matched"], ascending=[False]).reset_index(drop=True)
    # take a larger pool then sample for diversity
    pool = tmp.head(max(n * 5, n)).copy()
    idx = list(pool.index)
    rng.shuffle(idx)
    pick = idx[: int(min(n, len(idx)))]
    return pool.loc[pick].reset_index(drop=True)


def run(cfg_path: Path) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    out_root = cfg.out_root
    eval_dir = cfg.output_dir if cfg.output_dir is not None else (out_root / "Evaluation")
    fig_dir = eval_dir / "figures" / "qualitative_examples"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load manifests
    wdf = pd.read_parquet(out_root / "meta" / "windows_manifest.parquet")
    ensure_cols(wdf, ["window_id", "row", "col", "size", "split", "class_dir", "roi_id", "kind"], name="windows_manifest")
    wmap = {str(r["window_id"]): r for r in wdf.to_dict(orient="records")}

    mdf = pd.read_parquet(eval_dir / "matches.parquet")
    ensure_cols(mdf, ["pair_key", "kind", "window_id_A", "window_id_B", "abs_x", "abs_y", "center_dist"], name="matches")

    pdf = pd.read_parquet(eval_dir / "pair_match_summary.parquet")
    ensure_cols(pdf, ["pair_key", "kind", "window_id_A", "window_id_B", "roi_id", "split", "class_dir"], name="pair_match_summary")
    if "n_matched" not in pdf.columns:
        # reconstruct from matches
        nn = mdf.groupby(["pair_key", "kind"], as_index=False).size().rename(columns={"size": "n_matched"})
        pdf = pdf.merge(nn, on=["pair_key", "kind"], how="left", validate="one_to_one")
        pdf["n_matched"] = pdf["n_matched"].fillna(0).astype(int)

    # Build comparisons for multiscale if present
    if "comparison" not in pdf.columns and "size_A" in pdf.columns and "size_B" in pdf.columns:
        pass

    # Stratified selection:
    kinds = sorted(pdf["kind"].astype(str).unique().tolist())
    if kinds == ["overlap"]:
        sel = _select_pairs(pdf[pdf["n_matched"] > 0], n=int(cfg.n_examples), seed=int(cfg.seed))
    else:
        # multiscale: pick ~half from 500vs1000 and half from 2000vs1000 if both exist
        # infer from window_id sizes via windows_manifest
        def _pair_label(row):
            wa = wmap.get(str(row["window_id_A"]), None)
            wb = wmap.get(str(row["window_id_B"]), None)
            if wa is None or wb is None:
                return "unknown"
            return f"{int(wa['size'])}vs{int(wb['size'])}"

        tmp = pdf.copy()
        tmp["comp"] = [_pair_label(r) for r in tmp.to_dict(orient="records")]
        a = tmp[(tmp["comp"] == "500vs1000") & (tmp["n_matched"] > 0)]
        b = tmp[(tmp["comp"] == "2000vs1000") & (tmp["n_matched"] > 0)]
        # If only one comparison exists (e.g. split evaluation), sample from that one.
        if len(a) > 0 and len(b) == 0:
            sel = _select_pairs(a, n=int(cfg.n_examples), seed=int(cfg.seed) + 1)
        elif len(b) > 0 and len(a) == 0:
            sel = _select_pairs(b, n=int(cfg.n_examples), seed=int(cfg.seed) + 2)
        else:
            n1 = int(cfg.n_examples // 2 + cfg.n_examples % 2)
            n2 = int(cfg.n_examples - n1)
            sel = pd.concat(
                [_select_pairs(a, n=n1, seed=cfg.seed + 1), _select_pairs(b, n=n2, seed=cfg.seed + 2)],
                ignore_index=True,
            )

    import matplotlib.pyplot as plt

    outputs: List[str] = []
    for i, pr in enumerate(sel.to_dict(orient="records"), start=1):
        pair_key = str(pr["pair_key"])
        kind = str(pr["kind"])
        win_a = str(pr["window_id_A"])
        win_b = str(pr["window_id_B"])
        split = str(pr["split"])
        class_dir = str(pr["class_dir"])
        roi_id = str(pr["roi_id"])

        wa = wmap.get(win_a)
        wb = wmap.get(win_b)
        if wa is None or wb is None:
            continue

        # load assets
        img_a = _load_img_rgb(_tile_path(out_root, split=split, class_dir=class_dir, roi_id=roi_id, window_id=win_a))
        img_b = _load_img_rgb(_tile_path(out_root, split=split, class_dir=class_dir, roi_id=roi_id, window_id=win_b))
        m_a = _load_mask(_mask_path(out_root, split=split, class_dir=class_dir, roi_id=roi_id, window_id=win_a))
        m_b = _load_mask(_mask_path(out_root, split=split, class_dir=class_dir, roi_id=roi_id, window_id=win_b))

        # matched centers in absolute coords (use matches)
        mm = mdf[(mdf["pair_key"].astype(str) == pair_key) & (mdf["kind"].astype(str) == kind)]
        abs_xy = mm[["abs_x", "abs_y"]].to_numpy(dtype=np.float32)

        # per-window local centers for plotting on individual panels
        xy_a_local = abs_xy.copy()
        xy_a_local[:, 0] -= float(wa["col"])
        xy_a_local[:, 1] -= float(wa["row"])
        xy_b_local = abs_xy.copy()
        xy_b_local[:, 0] -= float(wb["col"])
        xy_b_local[:, 1] -= float(wb["row"])

        # union canvas in ROI coords
        ra = _window_rect(wa)
        rb = _window_rect(wb)
        r0 = min(ra[0], rb[0])
        c0 = min(ra[1], rb[1])
        r1 = max(ra[2], rb[2])
        c1 = max(ra[3], rb[3])
        H = int(r1 - r0)
        W = int(c1 - c0)

        can_a = np.zeros((H, W, 3), dtype=np.uint8)
        can_b = np.zeros((H, W, 3), dtype=np.uint8)
        _paste_into(can_a, img_a, top=int(wa["row"] - r0), left=int(wa["col"] - c0))
        _paste_into(can_b, img_b, top=int(wb["row"] - r0), left=int(wb["col"] - c0))
        overlay_img = _blend(can_a, can_b, alpha=float(cfg.overlay_alpha))

        # masks overlay
        mask_a_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        mask_b_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        ma_rgb = _mask_edge_to_rgb(m_a, (255, 0, 0))  # red edge
        mb_rgb = _mask_edge_to_rgb(m_b, (0, 255, 255))  # cyan edge
        _paste_into(mask_a_rgb, ma_rgb, top=int(wa["row"] - r0), left=int(wa["col"] - c0))
        _paste_into(mask_b_rgb, mb_rgb, top=int(wb["row"] - r0), left=int(wb["col"] - c0))
        overlay_mask = np.clip(mask_a_rgb.astype(np.int16) + mask_b_rgb.astype(np.int16), 0, 255).astype(np.uint8)

        # intersection rect (inset) for visual cue
        inter = _rect_intersect(ra, rb)
        inter_in = _rect_inset(inter, int(cfg.inset_px)) if inter is not None else None

        fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.0))
        ax = axes[0, 0]
        ax.imshow(img_a)
        _scatter_points(ax, xy_a_local, color="red", s=3.0)
        ax.set_title(f"A image ({wa['size']}), centers")
        ax.axis("off")

        ax = axes[0, 1]
        ax.imshow(img_b)
        _scatter_points(ax, xy_b_local, color="cyan", s=3.0)
        ax.set_title(f"B image ({wb['size']}), centers")
        ax.axis("off")

        ax = axes[0, 2]
        ax.imshow(overlay_img)
        if abs_xy.size:
            ax.scatter(abs_xy[:, 0] - c0, abs_xy[:, 1] - r0, s=3, c="white", linewidths=0)
        if inter_in is not None:
            rr0, cc0, rr1, cc1 = inter_in
            ax.add_patch(
                plt.Rectangle((cc0 - c0, rr0 - r0), cc1 - cc0, rr1 - rr0, fill=False, edgecolor="white", linewidth=1)
            )
        ax.set_title("A/B overlay (ROI coords)")
        ax.axis("off")

        ax = axes[1, 0]
        ax.imshow(_mask_edge_to_rgb(m_a, (255, 0, 0)))
        _scatter_points(ax, xy_a_local, color="red", s=3.0)
        ax.set_title("A mask (red) + centers")
        ax.axis("off")

        ax = axes[1, 1]
        ax.imshow(_mask_edge_to_rgb(m_b, (0, 255, 255)))
        _scatter_points(ax, xy_b_local, color="cyan", s=3.0)
        ax.set_title("B mask (cyan) + centers")
        ax.axis("off")

        ax = axes[1, 2]
        ax.imshow(overlay_mask)
        if abs_xy.size:
            ax.scatter(abs_xy[:, 0] - c0, abs_xy[:, 1] - r0, s=3, c="white", linewidths=0)
        if inter_in is not None:
            rr0, cc0, rr1, cc1 = inter_in
            ax.add_patch(
                plt.Rectangle((cc0 - c0, rr0 - r0), cc1 - cc0, rr1 - rr0, fill=False, edgecolor="white", linewidth=1)
            )
        ax.set_title("Mask overlay (red/cyan) + centers")
        ax.axis("off")

        fig.suptitle(f"{out_root.name}  {kind}  pair={pair_key}  roi={roi_id}  n_matched={int(pr.get('n_matched', -1))}", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        out_path = fig_dir / f"example{i:02d}_{out_root.name}_{pair_key}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        outputs.append(str(out_path))

    summary = {"out_root": str(out_root), "n_examples": int(len(outputs)), "outputs": outputs}
    write_json(fig_dir / "qualitative_examples_summary.json", summary)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Generate qualitative example figures (images/masks/overlays)")
    p.add_argument("-c", "--config", type=str, required=True)
    args = p.parse_args(argv)
    run(Path(args.config).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

