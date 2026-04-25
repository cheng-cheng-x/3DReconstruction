from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset


def _normalize(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.maximum(n, eps)
    return v / n


def _fibonacci_sphere(k: int) -> np.ndarray:
    # Deterministic near-uniform points on unit sphere.
    k = int(max(4, k))
    i = np.arange(k, dtype=np.float64)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    z = 1.0 - 2.0 * (i + 0.5) / float(k)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    theta = 2.0 * math.pi * i / phi
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _angles_2d(m: int) -> np.ndarray:
    m = int(max(8, m))
    t = np.linspace(0.0, 2.0 * math.pi, num=m, endpoint=False, dtype=np.float32)
    return t


def _build_knn_edges(xy: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    n = int(xy.shape[0])
    if n <= 1:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    k_eff = int(max(1, min(k, n - 1)))
    d = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(d, np.inf)
    nn_idx = np.argpartition(d, kth=np.arange(k_eff), axis=1)[:, :k_eff]
    src = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    dst = nn_idx.reshape(-1).astype(np.int64, copy=False)
    return src, dst


def _ray_lengths_for_label(mask: np.ndarray, label_id: int, cx: float, cy: float, angles: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((angles.shape[0],), dtype=np.float32)
    max_r = float(math.hypot(h, w))
    # step=0.5 keeps speed/quality balance.
    step = 0.5
    for i, th in enumerate(angles.tolist()):
        ct = math.cos(float(th))
        st = math.sin(float(th))
        r = 0.0
        last_in = 0.0
        while r <= max_r:
            x = cx + r * ct
            y = cy + r * st
            xi = int(round(x))
            yi = int(round(y))
            if xi < 0 or xi >= w or yi < 0 or yi >= h:
                break
            if int(mask[yi, xi]) == int(label_id):
                last_in = r
                r += step
                continue
            break
        out[i] = float(last_in)
    return out


def _mask_centers(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = mask.reshape(-1).astype(np.int64, copy=False)
    nz_idx = np.flatnonzero(labels > 0)
    if nz_idx.size == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    nz_labels = labels[nz_idx]
    max_label = int(nz_labels.max())
    counts = np.bincount(nz_labels, minlength=max_label + 1)
    valid = np.nonzero(counts[1:] > 0)[0] + 1
    w = mask.shape[1]
    ys = (nz_idx // w).astype(np.float64)
    xs = (nz_idx % w).astype(np.float64)
    sum_x = np.bincount(nz_labels, weights=xs, minlength=max_label + 1)
    sum_y = np.bincount(nz_labels, weights=ys, minlength=max_label + 1)
    cx = (sum_x[valid] / counts[valid]).astype(np.float32)
    cy = (sum_y[valid] / counts[valid]).astype(np.float32)
    return valid.astype(np.int64), cx, cy


def _migrate_path(s: str) -> str:
    src = "/export/home/bs2021/haocheng/3DReconstruction/Raw_Data/"
    dst = "/export/home/bs2021/haocheng/Data/3DReconstruction/Raw_Data/"
    return s.replace(src, dst)


def _resolve_image_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    q = Path(_migrate_path(path_str))
    return q if q.exists() else p


def _resolve_run_root(cfg: Dict[str, Any], run_id: str) -> Path:
    out = Path(str(cfg["output_root"]))
    cancer = str(cfg["cancer_type"]).upper()
    run_root = out / cancer / run_id
    if not run_root.exists():
        raise FileNotFoundError(f"run root not found: {run_root}")
    return run_root


@dataclass
class StarDirs:
    root: Path
    data: Path
    checkpoints: Path
    predictions: Path
    figures: Path
    logs: Path
    meta: Path


def _ensure_star_dirs(run_root: Path) -> StarDirs:
    root = run_root / "StarConvex"
    d = StarDirs(
        root=root,
        data=root / "Data",
        checkpoints=root / "Checkpoints",
        predictions=root / "Predictions",
        figures=root / "Figures",
        logs=root / "Logs",
        meta=root / "Meta",
    )
    for p in [d.root, d.data, d.checkpoints, d.predictions, d.figures, d.logs, d.meta]:
        p.mkdir(parents=True, exist_ok=True)
    return d


class StarPatchDataset(Dataset):
    def __init__(self, index_df: pd.DataFrame) -> None:
        self.index_df = index_df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.index_df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.index_df.iloc[idx]
        npz_path = Path(str(row["sample_path"]))
        x = np.load(npz_path, allow_pickle=False)
        return {
            "patch_id": str(x["patch_id"]),
            "xy": x["xy"].astype(np.float32),
            "rho2d": x["rho2d"].astype(np.float32),
            "edge_src": x["edge_src"].astype(np.int64),
            "edge_dst": x["edge_dst"].astype(np.int64),
            "edge_feat": x["edge_feat"].astype(np.float32),
            "label_id": x["label_id"].astype(np.int64),
            "mask_area": x["mask_area"].astype(np.float32),
        }


def _merge_samples_for_batch(samples: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    if not samples:
        raise ValueError("empty samples for batch merge")

    xs: List[torch.Tensor] = []
    xys: List[torch.Tensor] = []
    rho2ds: List[torch.Tensor] = []
    edge_srcs: List[torch.Tensor] = []
    edge_dsts: List[torch.Tensor] = []
    edge_feats: List[torch.Tensor] = []
    mask_areas: List[torch.Tensor] = []
    node_ptr: List[int] = [0]
    edge_ptr: List[int] = [0]
    node_off = 0
    edge_off = 0

    for s in samples:
        xy = torch.tensor(s["xy"], dtype=torch.float32, device=device)
        rho2d = torch.tensor(s["rho2d"], dtype=torch.float32, device=device)
        x = torch.cat([xy, rho2d], dim=1)
        es = torch.tensor(s["edge_src"], dtype=torch.long, device=device) + node_off
        ed = torch.tensor(s["edge_dst"], dtype=torch.long, device=device) + node_off
        ef = torch.tensor(s["edge_feat"], dtype=torch.float32, device=device)
        ma = torch.tensor(s["mask_area"], dtype=torch.float32, device=device)

        xs.append(x)
        xys.append(xy)
        rho2ds.append(rho2d)
        edge_srcs.append(es)
        edge_dsts.append(ed)
        edge_feats.append(ef)
        mask_areas.append(ma)

        node_off += int(x.shape[0])
        edge_off += int(es.shape[0])
        node_ptr.append(node_off)
        edge_ptr.append(edge_off)

    return {
        "x": torch.cat(xs, dim=0),
        "xy": torch.cat(xys, dim=0),
        "rho2d": torch.cat(rho2ds, dim=0),
        "edge_src": torch.cat(edge_srcs, dim=0) if edge_srcs else torch.zeros((0,), dtype=torch.long, device=device),
        "edge_dst": torch.cat(edge_dsts, dim=0) if edge_dsts else torch.zeros((0,), dtype=torch.long, device=device),
        "edge_feat": torch.cat(edge_feats, dim=0) if edge_feats else torch.zeros((0, 3), dtype=torch.float32, device=device),
        "mask_area": torch.cat(mask_areas, dim=0),
        "node_ptr": node_ptr,
        "edge_ptr": edge_ptr,
    }


def _pack_edge_gate(edge_feat: torch.Tensor, hidden_dim: int) -> torch.Tensor:
    # Utility for unit tests/debug shape checks.
    return torch.zeros((edge_feat.shape[0], hidden_dim), dtype=edge_feat.dtype, device=edge_feat.device)


class EdgeMPNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.msg_lin = nn.Linear(hidden_dim, hidden_dim)
        self.edge_gate = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        if edge_src.numel() == 0:
            return h
        msg_j = self.msg_lin(h[edge_dst])
        g = torch.sigmoid(self.edge_gate(edge_feat))
        m_ij = msg_j * g
        agg = torch.zeros_like(h)
        agg.index_add_(0, edge_src, m_ij)
        deg = torch.zeros((h.shape[0],), dtype=h.dtype, device=h.device)
        deg.index_add_(0, edge_src, torch.ones_like(edge_src, dtype=h.dtype))
        deg = torch.clamp(deg, min=1.0).unsqueeze(1)
        agg = agg / deg
        delta = self.upd(torch.cat([h, agg], dim=1))
        return h + delta


class StarConvexMPNN(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden_dim: int, layers: int, k_dirs: int, dropout: float) -> None:
        super().__init__()
        self.k_dirs = int(k_dirs)
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList([EdgeMPNNLayer(hidden_dim, edge_dim, dropout=dropout) for _ in range(max(1, layers))])
        self.head_shift = nn.Linear(hidden_dim, 2)
        self.head_z = nn.Linear(hidden_dim, 1)
        self.head_r = nn.Linear(hidden_dim, self.k_dirs)

    def forward(self, x: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor, edge_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.enc(x)
        for lyr in self.layers:
            h = lyr(h, edge_src=edge_src, edge_dst=edge_dst, edge_feat=edge_feat)
        shift = self.head_shift(h)
        z_raw = self.head_z(h).squeeze(1)
        r_raw = self.head_r(h)
        return {"shift": shift, "z_raw": z_raw, "r_raw": r_raw}


def _edge_unique_pairs(edge_src: torch.Tensor, edge_dst: torch.Tensor) -> torch.Tensor:
    if edge_src.numel() == 0:
        return torch.zeros((0, 2), dtype=torch.long, device=edge_src.device)
    a = torch.minimum(edge_src, edge_dst)
    b = torch.maximum(edge_src, edge_dst)
    p = torch.stack([a, b], dim=1)
    p = torch.unique(p, dim=0)
    p = p[p[:, 0] != p[:, 1]]
    return p


def _direction_knn(dirs: torch.Tensor, k: int = 6) -> torch.Tensor:
    d = torch.cdist(dirs, dirs, p=2.0)
    n = d.shape[0]
    k_eff = max(1, min(int(k), n - 1))
    d.fill_diagonal_(1e9)
    idx = torch.topk(d, k=k_eff, largest=False, dim=1).indices
    return idx


def _interp_radius(r: torch.Tensor, dirs3d: torch.Tensor, v: torch.Tensor, beta: float = 20.0) -> torch.Tensor:
    # r: [N,K], dirs3d:[K,3], v:[N,M,3] -> [N,M]
    sim = torch.einsum("nmc,kc->nmk", v, dirs3d)
    w = torch.softmax(beta * sim, dim=2)
    return torch.einsum("nmk,nk->nm", w, r)


def _losses_for_patch(
    sample: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    dirs3d: torch.Tensor,
    dirs3d_nei: torch.Tensor,
    cfg: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    eps = 1e-6
    xy = sample["xy"]  # [N,2]
    rho2d = sample["rho2d"]  # [N,M]
    edge_src = sample["edge_src"]
    edge_dst = sample["edge_dst"]
    mask_area = sample["mask_area"]

    n, m = rho2d.shape
    shift = out["shift"]  # [N,2]
    z_max = float(cfg["starconvex"]["model"].get("z_max", 60.0))
    r_min = float(cfg["starconvex"]["model"].get("r_min", 0.5))
    z = z_max * torch.sigmoid(out["z_raw"])  # [N]
    r = F.softplus(out["r_raw"]) + r_min  # [N,K]

    angles = torch.tensor(_angles_2d(m), dtype=xy.dtype, device=xy.device)
    e = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)  # [M,2]

    # contain/margin in slice plane (z=0 vector from center).
    delta = -shift.unsqueeze(1)  # [N,1,2]
    q = delta + rho2d.unsqueeze(2) * e.unsqueeze(0)  # [N,M,2]
    ell = torch.norm(q, dim=2)  # [N,M]
    v2 = q / torch.clamp(ell.unsqueeze(2), min=eps)
    v3 = torch.cat([v2, torch.zeros((n, m, 1), dtype=xy.dtype, device=xy.device)], dim=2)
    r_use = _interp_radius(r, dirs3d=dirs3d, v=v3)

    l_contain = F.relu(ell - r_use).pow(2).mean()
    gamma = r_use - ell
    tau_in = float(cfg["starconvex"]["loss"]["tau_in"])
    tau_out = float(cfg["starconvex"]["loss"]["tau_out"])
    lam_loose = float(cfg["starconvex"]["loss"].get("lambda_loose", 1.0))
    l_margin = (F.relu(tau_in - gamma).pow(2) + lam_loose * F.relu(gamma - tau_out).pow(2)).mean()

    # pair projection separation (sampled on graph pairs).
    pairs = _edge_unique_pairs(edge_src, edge_dst)
    if pairs.numel() == 0:
        l_pair = torch.zeros((), dtype=xy.dtype, device=xy.device)
    else:
        max_pairs = int(cfg["starconvex"]["loss"].get("pair_max_pairs", 1024))
        if pairs.shape[0] > max_pairs:
            pidx = torch.randperm(pairs.shape[0], device=pairs.device)[:max_pairs]
            pairs = pairs[pidx]
        i = pairs[:, 0]
        j = pairs[:, 1]
        c = torch.cat([xy + shift, z.unsqueeze(1)], dim=1)  # [N,3]
        pa = c[i].unsqueeze(1) + r[i].unsqueeze(2) * dirs3d.unsqueeze(0)  # [P,K,3]
        pb = c[j].unsqueeze(1) + r[j].unsqueeze(2) * dirs3d.unsqueeze(0)  # [P,K,3]
        # projection test directions subset
        test_n = int(cfg["starconvex"]["loss"].get("pair_test_dirs", 48))
        test_n = max(4, min(test_n, dirs3d.shape[0]))
        v = dirs3d[:test_n]  # [V,3]
        pa_proj = torch.einsum("pkc,vc->pkv", pa, v)
        pb_proj = torch.einsum("pkc,vc->pkv", pb, v)
        Ma = pa_proj.max(dim=1).values
        ma = pa_proj.min(dim=1).values
        Mb = pb_proj.max(dim=1).values
        mb = pb_proj.min(dim=1).values
        s1 = mb - Ma
        s2 = ma - Mb
        sv = torch.maximum(s1, s2)
        S = sv.max(dim=1).values
        tau_min = float(cfg["starconvex"]["loss"]["tau_min"])
        tau_max = float(cfg["starconvex"]["loss"]["tau_max"])
        lam_far = float(cfg["starconvex"]["loss"].get("lambda_far", 1.0))
        l_pair = (F.relu(tau_min - S).pow(2) + lam_far * F.relu(S - tau_max).pow(2)).mean()

    # smooth on direction graph
    nei_r = r[:, dirs3d_nei]  # [N,K,kn]
    l_smooth = (r.unsqueeze(2) - nei_r).pow(2).mean()
    l_shift = shift.pow(2).sum(dim=1).mean()

    # N/C ratio constraint:
    # 1) nucleus volume from input 2D mask area A via equivalent-sphere assumption:
    #    r_nuc = sqrt(A/pi), V_nuc = 4/3*pi*r_nuc^3
    # 2) predicted 3D cell volume from star-convex radii:
    #    V_cell ~= (4*pi/(3*K)) * sum_k r_k^3  (uniform directions on sphere)
    area = torch.clamp(mask_area, min=1.0)
    r_nuc = torch.sqrt(area / math.pi)
    v_nuc = (4.0 * math.pi / 3.0) * torch.pow(r_nuc, 3.0)
    k_dirs = float(max(1, r.shape[1]))
    v_cell = (4.0 * math.pi / (3.0 * k_dirs)) * torch.sum(torch.pow(r, 3.0), dim=1)
    ncr = v_nuc / torch.clamp(v_cell, min=eps)
    ncr_min = float(cfg["starconvex"]["loss"].get("ncr_min", 0.10))
    ncr_max = float(cfg["starconvex"]["loss"].get("ncr_max", 0.60))
    lam_ncr_hi = float(cfg["starconvex"]["loss"].get("lambda_ncr_high", 1.0))
    l_ncr = (F.relu(ncr_min - ncr).pow(2) + lam_ncr_hi * F.relu(ncr - ncr_max).pow(2)).mean()

    lam = cfg["starconvex"]["loss"]
    loss = (
        float(lam["lambda_contain"]) * l_contain
        + float(lam["lambda_margin"]) * l_margin
        + float(lam["lambda_pair"]) * l_pair
        + float(lam["lambda_smooth"]) * l_smooth
        + float(lam["lambda_shift"]) * l_shift
        + float(lam.get("lambda_ncr", 0.2)) * l_ncr
    )
    return {
        "loss": loss,
        "l_contain": l_contain,
        "l_margin": l_margin,
        "l_pair": l_pair,
        "l_smooth": l_smooth,
        "l_shift": l_shift,
        "l_ncr": l_ncr,
    }


def run_build_starconvex_data(cfg: Dict[str, Any], run_id: str, logger) -> Dict[str, Any]:
    run_root = _resolve_run_root(cfg, run_id)
    dirs = _ensure_star_dirs(run_root)
    star = cfg["starconvex"]
    m = int(star["directions_2d"])
    k = int(star["directions_3d"])
    graph_k = int(star["graph_k"])
    smoke_n = int(star["data"]["smoke_patches"])
    reuse_if_exists = bool(star["data"].get("reuse_if_exists", True))

    index_path = dirs.data / "index.parquet"
    index_smoke_path = dirs.data / "index_smoke.parquet"
    sample_dir = dirs.data / "samples"
    dirs3d_path = dirs.root / "dirs3d.npy"
    angles2d_path = dirs.root / "angles2d.npy"
    has_cache = (
        index_path.exists()
        and index_smoke_path.exists()
        and sample_dir.exists()
        and any(sample_dir.glob("*.npz"))
        and dirs3d_path.exists()
        and angles2d_path.exists()
    )
    if reuse_if_exists and has_cache:
        idx_df = pd.read_parquet(index_path)
        smoke_df = pd.read_parquet(index_smoke_path)
        summary = {
            "run_id": run_id,
            "run_root": str(run_root),
            "n_total": int(len(idx_df)),
            "n_success": int(len(idx_df)),
            "n_failed": 0,
            "n_smoke": int(len(smoke_df)),
            "index_path": str(index_path),
            "elapsed_s": 0.0,
            "skipped_build": True,
            "reason": "reuse cached StarConvex data",
        }
        (dirs.meta / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        logger.info(
            "build-starconvex-data skipped: cache hit index=%s smoke=%s samples=%s",
            index_path,
            index_smoke_path,
            sample_dir,
        )
        return summary

    manifest = pd.read_csv(Path(str(cfg["manifest_path"])))
    manifest = manifest.drop_duplicates(subset=["patch_id"]).reset_index(drop=True)
    masks_root = run_root / "Cellpose" / "masks_npy"

    angles = _angles_2d(m)
    dirs3d = _fibonacci_sphere(k)
    np.save(dirs.root / "dirs3d.npy", dirs3d, allow_pickle=False)
    np.save(dirs.root / "angles2d.npy", angles, allow_pickle=False)

    sample_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for i, row in manifest.iterrows():
        patch_id = str(row["patch_id"])
        try:
            mask_path = masks_root / f"{patch_id.replace('/', '__')}.npy"
            if not mask_path.exists():
                raise FileNotFoundError(f"mask missing: {mask_path}")
            mask = np.load(mask_path, allow_pickle=False)
            if mask.ndim != 2:
                mask = np.squeeze(mask)
            mask = np.asarray(mask, dtype=np.int32)

            labels, cx, cy = _mask_centers(mask)
            if labels.size == 0:
                raise RuntimeError("no foreground labels")
            rho = np.stack(
                [_ray_lengths_for_label(mask=mask, label_id=int(lab), cx=float(x), cy=float(y), angles=angles) for lab, x, y in zip(labels, cx, cy)],
                axis=0,
            ).astype(np.float32)
            xy = np.stack([cx, cy], axis=1).astype(np.float32)
            src, dst = _build_knn_edges(xy=xy, k=graph_k)
            patch_size = float(row.get("patch_size", cfg.get("patch_size", 1000)))
            dx = (xy[dst, 0] - xy[src, 0]) / max(patch_size, 1.0)
            dy = (xy[dst, 1] - xy[src, 1]) / max(patch_size, 1.0)
            dist = np.sqrt(dx * dx + dy * dy).astype(np.float32)
            edge_feat = np.stack([dx.astype(np.float32), dy.astype(np.float32), dist], axis=1)
            areas = np.array([np.sum(mask == int(lab)) for lab in labels], dtype=np.float32)

            out_npz = sample_dir / f"{patch_id}.npz"
            np.savez_compressed(
                out_npz,
                patch_id=np.array(patch_id),
                xy=xy,
                rho2d=rho,
                label_id=labels.astype(np.int64),
                mask_area=areas,
                edge_src=src.astype(np.int64),
                edge_dst=dst.astype(np.int64),
                edge_feat=edge_feat.astype(np.float32),
            )
            rows.append(
                {
                    "patch_id": patch_id,
                    "sample_path": str(out_npz),
                    "split": str(row.get("split", "train")),
                    "n_nodes": int(xy.shape[0]),
                    "n_edges": int(src.shape[0]),
                    "image_path": str(_resolve_image_path(str(row.get("image_path", "")))),
                    "mask_path": str(mask_path),
                }
            )
            if i < 5 or (i + 1) % 500 == 0:
                logger.info("build patch %d/%d id=%s nodes=%d edges=%d", i + 1, len(manifest), patch_id, xy.shape[0], src.shape[0])
        except Exception as e:
            fail_rows.append({"patch_id": patch_id, "error": str(e)})

    index_df = pd.DataFrame(rows)
    index_df.to_parquet(index_path, index=False)
    index_df.to_csv(dirs.data / "index.csv", index=False)
    pd.DataFrame(fail_rows).to_csv(dirs.meta / "build_failures.csv", index=False)

    # deterministic smoke subset.
    if len(index_df) > 0:
        rng = np.random.default_rng(int(cfg.get("seed", 42)))
        n = min(smoke_n, len(index_df))
        idx = rng.choice(len(index_df), size=n, replace=False)
        smoke_df = index_df.iloc[np.sort(idx)].reset_index(drop=True)
    else:
        smoke_df = index_df.copy()
    smoke_df.to_parquet(dirs.data / "index_smoke.parquet", index=False)
    smoke_df.to_csv(dirs.data / "index_smoke.csv", index=False)

    summary = {
        "run_id": run_id,
        "run_root": str(run_root),
        "n_total": int(len(manifest)),
        "n_success": int(len(index_df)),
        "n_failed": int(len(fail_rows)),
        "n_smoke": int(len(smoke_df)),
        "index_path": str(index_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("build-starconvex-data done success=%d failed=%d smoke=%d", len(index_df), len(fail_rows), len(smoke_df))
    return summary


def _select_index_for_stage(dirs: StarDirs, stage: str) -> pd.DataFrame:
    stage = str(stage).lower()
    if stage == "smoke":
        p = dirs.data / "index_smoke.parquet"
    else:
        p = dirs.data / "index.parquet"
    if not p.exists():
        raise FileNotFoundError(f"index file missing: {p}")
    return pd.read_parquet(p)


def run_train_starconvex(cfg: Dict[str, Any], run_id: str, stage: str, logger) -> Dict[str, Any]:
    run_root = _resolve_run_root(cfg, run_id)
    dirs = _ensure_star_dirs(run_root)
    stage = str(stage).lower()
    index_df = _select_index_for_stage(dirs, stage=stage)
    if index_df.empty:
        raise RuntimeError("empty training index")

    star = cfg["starconvex"]
    model_cfg = star["model"]
    train_cfg = star["train"]
    dirs3d_np = np.load(dirs.root / "dirs3d.npy")
    dirs3d = torch.tensor(dirs3d_np, dtype=torch.float32)
    dirs3d_nei = _direction_knn(dirs3d, k=int(model_cfg.get("dir_knn", 6)))

    dataset = StarPatchDataset(index_df=index_df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StarConvexMPNN(
        in_dim=int(star["directions_2d"]) + 2,
        edge_dim=3,
        hidden_dim=int(model_cfg["hidden_dim"]),
        layers=int(model_cfg["layers"]),
        k_dirs=int(star["directions_3d"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))

    epochs = int(train_cfg["epochs_smoke"] if stage == "smoke" else train_cfg["epochs_full"])
    max_patches = int(train_cfg.get("max_patches_per_epoch", 0))
    batch_size = int(max(1, train_cfg.get("batch_size", 1)))

    hist_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()
    for ep in range(1, epochs + 1):
        ep_loss = []
        ep_terms: Dict[str, List[float]] = {
            "l_contain": [],
            "l_margin": [],
            "l_pair": [],
            "l_smooth": [],
            "l_shift": [],
            "l_ncr": [],
        }
        order = np.random.permutation(len(dataset))
        if max_patches > 0:
            order = order[: max_patches]
        for step_start in range(0, len(order), batch_size):
            chunk = order[step_start : step_start + batch_size].tolist()
            if not chunk:
                continue
            samples = [dataset[int(idx)] for idx in chunk]
            merged = _merge_samples_for_batch(samples=samples, device=device)

            opt.zero_grad(set_to_none=True)
            out_all = model(
                x=merged["x"],
                edge_src=merged["edge_src"],
                edge_dst=merged["edge_dst"],
                edge_feat=merged["edge_feat"],
            )
            chunk_n = float(len(chunk))
            loss_total = torch.zeros((), dtype=merged["x"].dtype, device=device)
            for inner_i in range(len(chunk)):
                n0 = int(merged["node_ptr"][inner_i])
                n1 = int(merged["node_ptr"][inner_i + 1])
                e0 = int(merged["edge_ptr"][inner_i])
                e1 = int(merged["edge_ptr"][inner_i + 1])
                losses = _losses_for_patch(
                    sample={
                        "xy": merged["xy"][n0:n1],
                        "rho2d": merged["rho2d"][n0:n1],
                        "edge_src": merged["edge_src"][e0:e1] - n0,
                        "edge_dst": merged["edge_dst"][e0:e1] - n0,
                        "mask_area": merged["mask_area"][n0:n1],
                    },
                    out={
                        "shift": out_all["shift"][n0:n1],
                        "z_raw": out_all["z_raw"][n0:n1],
                        "r_raw": out_all["r_raw"][n0:n1],
                    },
                    dirs3d=dirs3d.to(device),
                    dirs3d_nei=dirs3d_nei.to(device),
                    cfg=cfg,
                )
                loss_total = loss_total + (losses["loss"] / chunk_n)

                ep_loss.append(float(losses["loss"].detach().cpu().item()))
                for k in ep_terms.keys():
                    ep_terms[k].append(float(losses[k].detach().cpu().item()))
                j = step_start + inner_i
                if j <= 3 and ep == 1:
                    logger.info(
                        "train patch %d/%d ep=%d loss=%.6f batch=%d merged_nodes=%d",
                        j,
                        len(order),
                        ep,
                        ep_loss[-1],
                        len(chunk),
                        int(merged["x"].shape[0]),
                    )

            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

        row = {
            "epoch": ep,
            "loss_total": float(np.mean(ep_loss)) if ep_loss else float("nan"),
            "loss_contain": float(np.mean(ep_terms["l_contain"])) if ep_terms["l_contain"] else float("nan"),
            "loss_margin": float(np.mean(ep_terms["l_margin"])) if ep_terms["l_margin"] else float("nan"),
            "loss_pair": float(np.mean(ep_terms["l_pair"])) if ep_terms["l_pair"] else float("nan"),
            "loss_smooth": float(np.mean(ep_terms["l_smooth"])) if ep_terms["l_smooth"] else float("nan"),
            "loss_shift": float(np.mean(ep_terms["l_shift"])) if ep_terms["l_shift"] else float("nan"),
            "loss_ncr": float(np.mean(ep_terms["l_ncr"])) if ep_terms["l_ncr"] else float("nan"),
        }
        hist_rows.append(row)
        logger.info(
            "epoch %d/%d total=%.6f contain=%.6f margin=%.6f pair=%.6f smooth=%.6f shift=%.6f ncr=%.6f",
            ep,
            epochs,
            row["loss_total"],
            row["loss_contain"],
            row["loss_margin"],
            row["loss_pair"],
            row["loss_smooth"],
            row["loss_shift"],
            row["loss_ncr"],
        )

    ckpt = {
        "model_state": model.state_dict(),
        "cfg": cfg,
        "run_id": run_id,
        "stage": stage,
        "dirs3d": dirs3d_np,
    }
    ckpt_path = dirs.checkpoints / f"starconvex_{stage}_{time.strftime('%Y%m%d_%H%M%S')}.pt"
    torch.save(ckpt, ckpt_path)
    hist_df = pd.DataFrame(hist_rows)
    hist_df.to_csv(dirs.meta / f"train_metrics_{stage}.csv", index=False)
    summary = {
        "run_id": run_id,
        "stage": stage,
        "epochs": epochs,
        "n_patches": int(len(index_df)),
        "ckpt_path": str(ckpt_path),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / f"train_summary_{stage}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _render_pred_overlay(image: np.ndarray, mask: np.ndarray, xy: np.ndarray, shift: np.ndarray) -> np.ndarray:
    base = Image.fromarray(image.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(base, mode="RGBA")
    b = np.zeros_like(mask, dtype=bool)
    b[1:, :] |= mask[1:, :] != mask[:-1, :]
    b[:-1, :] |= mask[:-1, :] != mask[1:, :]
    b[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    b[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    b &= mask > 0
    by, bx = np.where(b)
    for y, x in zip(by.tolist(), bx.tolist()):
        draw.point((x, y), fill=(60, 255, 90, 220))
    ctr = xy + shift
    for p in ctr.tolist():
        x, y = float(p[0]), float(p[1])
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 220, 40, 255))
    return np.asarray(base, dtype=np.uint8)


def run_predict_starconvex(cfg: Dict[str, Any], run_id: str, ckpt_path: str, logger) -> Dict[str, Any]:
    run_root = _resolve_run_root(cfg, run_id)
    dirs = _ensure_star_dirs(run_root)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    stage = str(ckpt.get("stage", "full"))
    index_df = _select_index_for_stage(dirs, stage=stage if stage in {"smoke", "full"} else "full")
    if index_df.empty:
        raise RuntimeError("empty predict index")

    star = cfg["starconvex"]
    model_cfg = star["model"]
    model = StarConvexMPNN(
        in_dim=int(star["directions_2d"]) + 2,
        edge_dim=3,
        hidden_dim=int(model_cfg["hidden_dim"]),
        layers=int(model_cfg["layers"]),
        k_dirs=int(star["directions_3d"]),
        dropout=float(model_cfg["dropout"]),
    )
    model.load_state_dict(ckpt["model_state"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    pred_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, row in index_df.iterrows():
        s = np.load(Path(str(row["sample_path"])), allow_pickle=False)
        patch_id = str(s["patch_id"])
        xy = torch.tensor(s["xy"], dtype=torch.float32, device=device)
        rho2d = torch.tensor(s["rho2d"], dtype=torch.float32, device=device)
        edge_src = torch.tensor(s["edge_src"], dtype=torch.long, device=device)
        edge_dst = torch.tensor(s["edge_dst"], dtype=torch.long, device=device)
        edge_feat = torch.tensor(s["edge_feat"], dtype=torch.float32, device=device)
        x = torch.cat([xy, rho2d], dim=1)
        with torch.no_grad():
            out = model(x=x, edge_src=edge_src, edge_dst=edge_dst, edge_feat=edge_feat)
            shift = out["shift"].detach().cpu().numpy()
            z = (float(model_cfg.get("z_max", 60.0)) * torch.sigmoid(out["z_raw"])).detach().cpu().numpy()
            r = (F.softplus(out["r_raw"]) + float(model_cfg.get("r_min", 0.5))).detach().cpu().numpy()
        xy_np = xy.detach().cpu().numpy()
        label_id = s["label_id"].astype(np.int64)
        for j in range(xy_np.shape[0]):
            pred_rows.append(
                {
                    "patch_id": patch_id,
                    "cell_id": int(j),
                    "label_id": int(label_id[j]) if j < len(label_id) else int(j + 1),
                    "x_obs": float(xy_np[j, 0]),
                    "y_obs": float(xy_np[j, 1]),
                    "dx": float(shift[j, 0]),
                    "dy": float(shift[j, 1]),
                    "x_pred": float(xy_np[j, 0] + shift[j, 0]),
                    "y_pred": float(xy_np[j, 1] + shift[j, 1]),
                    "z_pred": float(z[j]),
                    "r_mean": float(np.mean(r[j])),
                    "r_std": float(np.std(r[j])),
                    "radii_json": json.dumps(r[j].tolist(), ensure_ascii=False),
                }
            )
        if i < 3 or (i + 1) % 500 == 0:
            logger.info("predict patch %d/%d id=%s nodes=%d", i + 1, len(index_df), patch_id, xy_np.shape[0])

    pred_df = pd.DataFrame(pred_rows)
    out_parquet = dirs.predictions / "starconvex_cells.parquet"
    out_csv = dirs.predictions / "starconvex_cells.csv"
    pred_df.to_parquet(out_parquet, index=False)
    pred_df.to_csv(out_csv, index=False)

    # smoke visualization (first 20 patches from current index order).
    vis_ids = index_df["patch_id"].astype(str).head(20).tolist()
    vis_root = dirs.figures / "smoke20"
    vis_root.mkdir(parents=True, exist_ok=True)
    for pid in vis_ids:
        try:
            r = index_df[index_df["patch_id"].astype(str) == pid].iloc[0]
            image_path = _resolve_image_path(str(r["image_path"]))
            image = np.asarray(Image.open(image_path).convert("RGB"))
            mask = np.load(Path(str(r["mask_path"])), allow_pickle=False)
            if mask.ndim != 2:
                mask = np.squeeze(mask)
            sub = pred_df[pred_df["patch_id"] == pid].reset_index(drop=True)
            xy = sub[["x_obs", "y_obs"]].to_numpy(dtype=np.float32)
            sh = sub[["dx", "dy"]].to_numpy(dtype=np.float32)
            over = _render_pred_overlay(image=image, mask=np.asarray(mask, dtype=np.int32), xy=xy, shift=sh)
            patch_dir = vis_root / pid
            patch_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image.astype(np.uint8)).save(patch_dir / "raw.png")
            Image.fromarray(over.astype(np.uint8)).save(patch_dir / "overlay.png")
        except Exception:
            continue

    summary = {
        "run_id": run_id,
        "ckpt_path": str(ckpt_path),
        "n_rows": int(len(pred_df)),
        "out_parquet": str(out_parquet),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (dirs.meta / "predict_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
