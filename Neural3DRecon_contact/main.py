#!/usr/bin/env python3
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import html
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.measure import label, regionprops
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


REQUIRED_MANIFEST_COLS = ["patch_id", "cancer_type", "image_path", "width", "height", "split"]
REQUIRED_PATCH_MANIFEST_COLS = [
    "patch_id",
    "cancer_type",
    "source_image",
    "image_path",
    "width",
    "height",
    "left",
    "top",
    "patch_size",
    "tissue_ratio",
    "split",
    "seed",
]
REQUIRED_PATCH_SVS_MANIFEST_COLS = [
    "patch_id",
    "cancer_type",
    "source_image",
    "image_path",
    "width",
    "height",
    "left",
    "top",
    "patch_size",
    "tissue_ratio",
    "split",
    "seed",
    "svs_level",
]
REQUIRED_SOURCE_SUMMARY_COLS = ["source_image", "n_patches_selected", "n_candidates", "tissue_coverage_est"]
REQUIRED_NUCLEI_COLS = ["patch_id", "cell_id", "x", "y", "area", "r_nuc"]
NUCLEI_OUTPUT_COLS = REQUIRED_NUCLEI_COLS + ["centroid_x", "centroid_y"]
REQUIRED_PRED_COLS = ["patch_id", "cell_id", "x", "y", "z", "r_nuc", "R", "R_ratio"]
REQUIRED_METRIC_COLS = [
    "epoch",
    "loss_total",
    "loss_contact",
    "loss_contact_overlap_term",
    "loss_contact_gap_term",
    "loss_overlap",
    "loss_smooth",
    "mean_overlap",
    "mean_z",
    "std_z",
    "mean_R_ratio",
    "std_R_ratio",
]


@dataclass
class RunDirs:
    run_root: Path
    checkpoints: Path
    logs: Path
    figures: Path
    predictions: Path
    meta: Path


def load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_run_dirs(output_root: Path, run_id: str) -> RunDirs:
    run_root = output_root / run_id
    dirs = RunDirs(
        run_root=run_root,
        checkpoints=run_root / "Checkpoints",
        logs=run_root / "Logs",
        figures=run_root / "Figures",
        predictions=run_root / "Predictions",
        meta=run_root / "Meta",
    )
    for p in [dirs.run_root, dirs.checkpoints, dirs.logs, dirs.figures, dirs.predictions, dirs.meta]:
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("neural3drecon")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def compute_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def write_env_versions(path: Path) -> None:
    rows = []
    rows.append(f"python={sys.version.replace(os.linesep, ' ')}")
    rows.append(f"torch={getattr(torch, '__version__', 'unknown')}")
    rows.append(f"numpy={np.__version__}")
    rows.append(f"pandas={pd.__version__}")
    rows.append(f"matplotlib={matplotlib.__version__}")
    try:
        import cellpose  # type: ignore
        rows.append(f"cellpose={cellpose.__version__}")
    except Exception:
        rows.append("cellpose=not_available")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_run_meta(cfg: Dict, cfg_path: Path, dirs: RunDirs, repo_root: Path) -> None:
    save_yaml(cfg, dirs.meta / "run_config.yaml")
    write_env_versions(dirs.meta / "env_versions.txt")

    manifest_path = Path(cfg["manifest_path"])
    if manifest_path.exists():
        (dirs.meta / "manifest_sha1.txt").write_text(compute_sha1(manifest_path) + "\n", encoding="utf-8")
    else:
        (dirs.meta / "manifest_sha1.txt").write_text("missing_manifest\n", encoding="utf-8")

    (dirs.meta / "git_commit.txt").write_text(get_git_commit(repo_root) + "\n", encoding="utf-8")


def generate_run_id(tag: str = "baseline100") -> str:
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{now}_{tag}"


def simple_segment_nuclei(image_rgb: np.ndarray) -> np.ndarray:
    # Minimal fallback segmentation when Cellpose is not available.
    gray = image_rgb.mean(axis=2)
    thr = np.percentile(gray, 55)
    mask = gray < thr
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    labeled = label(mask)
    return labeled.astype(np.int32)


def _init_cellpose_model(
    use_gpu: bool = False,
    model_type: Optional[str] = None,
    pretrained_model: Optional[str] = None,
):
    from cellpose import models  # type: ignore

    # Support both older and newer Cellpose APIs.
    if hasattr(models, "Cellpose"):
        mt = model_type if model_type is not None else "nuclei"
        return models.Cellpose(model_type=mt, gpu=use_gpu)
    elif hasattr(models, "CellposeModel"):
        try:
            kwargs = {"gpu": use_gpu}
            if model_type is not None:
                kwargs["model_type"] = model_type
            if pretrained_model is not None:
                kwargs["pretrained_model"] = pretrained_model
            # Cellpose 4 defaults to pretrained_model='cpsam' when neither is set.
            return models.CellposeModel(**kwargs)
        except TypeError:
            return models.CellposeModel(gpu=use_gpu)
    raise RuntimeError("Unsupported cellpose.models API: no Cellpose or CellposeModel")


def cellpose_segment_nuclei(
    image_rgb: np.ndarray,
    use_gpu: bool = False,
    diameter: Optional[float] = None,
    model=None,
    model_type: Optional[str] = None,
    pretrained_model: Optional[str] = None,
) -> np.ndarray:
    if model is None:
        model = _init_cellpose_model(
            use_gpu=use_gpu,
            model_type=model_type,
            pretrained_model=pretrained_model,
        )
    out = model.eval(image_rgb, channels=[0, 0], diameter=diameter)
    if isinstance(out, (tuple, list)):
        masks = out[0]
    else:
        masks = out
    if masks is None:
        raise RuntimeError("Cellpose returned None masks")
    masks = np.asarray(masks)
    if masks.ndim > 2:
        masks = np.squeeze(masks)
    return masks.astype(np.int32)


def extract_nuclei_rows(patch_id: str, masks: np.ndarray) -> List[Dict]:
    props = regionprops(masks)
    rows: List[Dict] = []
    for idx, prop in enumerate(props):
        y, x = prop.centroid
        area = float(prop.area)
        if area <= 0:
            continue
        r_nuc = float(math.sqrt(area / math.pi))
        rows.append(
            {
                "patch_id": patch_id,
                "cell_id": idx,
                "x": float(x),
                "y": float(y),
                "area": area,
                "r_nuc": r_nuc,
                # Explicit centroid columns for downstream analysis; same source as x/y.
                "centroid_x": float(x),
                "centroid_y": float(y),
            }
        )
    return rows


def _segment_one_patch(
    row: pd.Series,
    idx: int,
    total_patches: int,
    backend: str,
    cellpose_ok: bool,
    allow_fallback: bool,
    use_gpu: bool,
    diameter: Optional[float],
    cellpose_model,
    model_type: Optional[str],
    pretrained_model: Optional[str],
    infer_lock: threading.Lock,
) -> Dict:
    patch_id = str(row["patch_id"])
    image_path = Path(str(row["image_path"]))
    w = int(row["width"])
    h = int(row["height"])
    patch_backend = "simple"
    t_patch_start = time.perf_counter()
    t_read = 0.0
    t_infer = 0.0
    t_post = 0.0
    worker_name = threading.current_thread().name

    try:
        t0 = time.perf_counter()
        image = np.array(Image.open(image_path).convert("RGB"))
        t_read = time.perf_counter() - t0

        t1 = time.perf_counter()
        if backend == "cellpose" and cellpose_ok:
            try:
                # Shared model is protected to keep GPU/CP-SAM inference safe across worker threads.
                with infer_lock:
                    masks = cellpose_segment_nuclei(
                        image,
                        use_gpu=use_gpu,
                        diameter=diameter,
                        model=cellpose_model,
                        model_type=model_type,
                        pretrained_model=pretrained_model,
                    )
                patch_backend = "cellpose"
            except Exception:
                if allow_fallback:
                    masks = simple_segment_nuclei(image)
                    patch_backend = "simple_fallback"
                else:
                    raise
        else:
            masks = simple_segment_nuclei(image)
            patch_backend = "simple"
        t_infer = time.perf_counter() - t1

        t2 = time.perf_counter()
        rows = extract_nuclei_rows(patch_id, masks)
        bad_x, bad_y, bad_r = validate_nuclei_rows(rows, w, h)
        t_post = time.perf_counter() - t2
        t_patch = time.perf_counter() - t_patch_start

        return {
            "ok": True,
            "idx": idx,
            "total": total_patches,
            "patch_id": patch_id,
            "image_path": str(image_path),
            "patch_backend": patch_backend,
            "rows": rows,
            "qc_row": {
                "patch_id": patch_id,
                "n_cells": len(rows),
                "bad_x": bad_x,
                "bad_y": bad_y,
                "bad_r": bad_r,
            },
            "stats_row": {
                "patch_id": patch_id,
                "worker": worker_name,
                "backend": patch_backend,
                "n_cells": len(rows),
                "read_s": round(t_read, 6),
                "infer_s": round(t_infer, 6),
                "post_s": round(t_post, 6),
                "total_s": round(t_patch, 6),
            },
            "t_read": t_read,
            "t_infer": t_infer,
            "t_post": t_post,
            "t_patch": t_patch,
        }
    except Exception as e:
        return {
            "ok": False,
            "idx": idx,
            "total": total_patches,
            "patch_id": patch_id,
            "image_path": str(image_path),
            "patch_backend": patch_backend,
            "error": str(e),
            "t_read": t_read,
            "t_infer": t_infer,
            "t_post": t_post,
            "t_patch": time.perf_counter() - t_patch_start,
            "worker": worker_name,
        }


def _stable_int_from_str(text: str) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def validate_nuclei_rows(rows: List[Dict], width: int, height: int) -> Tuple[int, int, int]:
    bad_x = 0
    bad_y = 0
    bad_r = 0
    for r in rows:
        if not (0 <= float(r["x"]) < width):
            bad_x += 1
        if not (0 <= float(r["y"]) < height):
            bad_y += 1
        if not (float(r["r_nuc"]) > 0):
            bad_r += 1
    return bad_x, bad_y, bad_r


def build_knn_indices(xy: torch.Tensor, k: int) -> torch.Tensor:
    # xy: [N,2], output: [N,k]
    n = xy.shape[0]
    if n <= 1:
        return torch.zeros((n, 0), dtype=torch.long, device=xy.device)
    k_eff = min(k, n - 1)
    dist = torch.cdist(xy, xy)
    dist.fill_diagonal_(float("inf"))
    knn = torch.topk(dist, k=k_eff, largest=False, dim=1).indices
    return knn


class SharedMLP(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_src: Optional[torch.Tensor] = None,
        edge_dst: Optional[torch.Tensor] = None,
        edge_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.net(x)


def map_geometry(raw_out: torch.Tensor, r_nuc: torch.Tensor, z_max: float, alpha: float, beta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    a = raw_out[:, 0]
    b = raw_out[:, 1]
    z = z_max * torch.sigmoid(a)
    r_ratio = alpha + (beta - alpha) * torch.sigmoid(b)
    R = r_nuc * r_ratio
    return z, R


def pairwise_terms(xy: torch.Tensor, z: torch.Tensor, R: torch.Tensor, knn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if xy.shape[0] == 0 or knn.shape[1] == 0:
        zero = torch.tensor(0.0, device=xy.device)
        return zero, zero

    src = torch.arange(xy.shape[0], device=xy.device).unsqueeze(1).expand_as(knn)
    dst = knn

    xy_src = xy[src]
    xy_dst = xy[dst]
    z_src = z[src]
    z_dst = z[dst]
    R_src = R[src]
    R_dst = R[dst]

    dxy = xy_src - xy_dst
    dz = z_src - z_dst
    dist = torch.sqrt(torch.sum(dxy * dxy, dim=-1) + dz * dz + 1e-8)

    overlap = F.relu(R_src + R_dst - dist)
    smooth = (z_src - z_dst) ** 2 + (R_src - R_dst) ** 2

    return overlap.mean(), smooth.mean()


def contact_band_terms(
    xy: torch.Tensor,
    z: torch.Tensor,
    R: torch.Tensor,
    knn: torch.Tensor,
    margin: float,
    lambda_gap: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if xy.shape[0] == 0 or knn.shape[1] == 0:
        zero = torch.tensor(0.0, device=xy.device)
        return zero, zero, zero, zero

    src = torch.arange(xy.shape[0], device=xy.device).unsqueeze(1).expand_as(knn)
    dst = knn

    xy_src = xy[src]
    xy_dst = xy[dst]
    z_src = z[src]
    z_dst = z[dst]
    R_src = R[src]
    R_dst = R[dst]

    dxy = xy_src - xy_dst
    dz = z_src - z_dst
    dist = torch.sqrt(torch.sum(dxy * dxy, dim=-1) + dz * dz + 1e-8)

    overlap_term = F.relu(R_src + R_dst - dist)
    gap_term = F.relu(dist - (R_src + R_dst) - float(margin))
    smooth = (z_src - z_dst) ** 2 + (R_src - R_dst) ** 2

    overlap_mean = overlap_term.mean()
    gap_mean = gap_term.mean()
    contact = overlap_mean + float(lambda_gap) * gap_mean
    return contact, overlap_mean, gap_mean, smooth.mean()


def contact_band_terms_from_edges(
    xy: torch.Tensor,
    z: torch.Tensor,
    R: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    margin: float,
    lambda_gap: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if xy.shape[0] == 0 or edge_src.numel() == 0:
        zero = torch.tensor(0.0, device=xy.device)
        return zero, zero, zero, zero

    xy_src = xy[edge_src]
    xy_dst = xy[edge_dst]
    z_src = z[edge_src]
    z_dst = z[edge_dst]
    R_src = R[edge_src]
    R_dst = R[edge_dst]

    dxy = xy_src - xy_dst
    dz = z_src - z_dst
    dist = torch.sqrt(torch.sum(dxy * dxy, dim=-1) + dz * dz + 1e-8)

    overlap_term = F.relu(R_src + R_dst - dist)
    gap_term = F.relu(dist - (R_src + R_dst) - float(margin))
    smooth = (z_src - z_dst) ** 2 + (R_src - R_dst) ** 2

    overlap_mean = overlap_term.mean()
    gap_mean = gap_term.mean()
    contact = overlap_mean + float(lambda_gap) * gap_mean
    return contact, overlap_mean, gap_mean, smooth.mean()


class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, edge_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim + edge_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_feat: torch.Tensor,
        self_loop: bool,
        apply_act: bool = True,
    ) -> torch.Tensor:
        n = h.shape[0]
        if n == 0:
            return h

        if edge_src.numel() == 0:
            agg = torch.zeros((n, self.lin_neigh.in_features), dtype=h.dtype, device=h.device)
            if self_loop:
                self_msg = torch.cat([h, torch.zeros((n, edge_feat.shape[1]), dtype=h.dtype, device=h.device)], dim=1)
                agg = self_msg
        else:
            # Message: neighbor embedding + relative edge geometry.
            msg = torch.cat([h[edge_dst], edge_feat], dim=1)
            agg = torch.zeros((n, msg.shape[1]), dtype=h.dtype, device=h.device)
            agg.index_add_(0, edge_src, msg)

            cnt = torch.zeros((n,), dtype=h.dtype, device=h.device)
            cnt.index_add_(0, edge_src, torch.ones_like(edge_src, dtype=h.dtype))
            if self_loop:
                self_msg = torch.cat([h, torch.zeros((n, edge_feat.shape[1]), dtype=h.dtype, device=h.device)], dim=1)
                agg = agg + self_msg
                cnt = cnt + 1.0
            cnt = cnt.clamp_min(1.0).unsqueeze(1)
            agg = agg / cnt

        out = self.lin_self(h) + self.lin_neigh(agg)
        if apply_act:
            out = F.relu(out)
            out = self.dropout(out)
        return out


class GraphSAGEPredictor(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, dropout: float, edge_dim: int, self_loop: bool) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("model.num_layers must be >= 1")
        self.self_loop = self_loop
        layers = []
        if num_layers == 1:
            layers.append(GraphSAGELayer(in_dim=in_dim, out_dim=hidden_dim, edge_dim=edge_dim, dropout=dropout))
        else:
            layers.append(GraphSAGELayer(in_dim=in_dim, out_dim=hidden_dim, edge_dim=edge_dim, dropout=dropout))
            for _ in range(num_layers - 1):
                layers.append(GraphSAGELayer(in_dim=hidden_dim, out_dim=hidden_dim, edge_dim=edge_dim, dropout=dropout))
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        x: torch.Tensor,
        edge_src: Optional[torch.Tensor] = None,
        edge_dst: Optional[torch.Tensor] = None,
        edge_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if edge_src is None or edge_dst is None or edge_feat is None:
            raise ValueError("GraphSAGEPredictor requires edge_src, edge_dst, edge_feat")
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(
                h=h,
                edge_src=edge_src,
                edge_dst=edge_dst,
                edge_feat=edge_feat,
                self_loop=self.self_loop,
                apply_act=(i < len(self.layers) - 1),
            )
        return self.head(h)


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_MANIFEST_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    return df


def load_nuclei(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"nuclei not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_NUCLEI_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"nuclei missing columns: {missing}")
    return df


def _build_tissue_mask(rgb: np.ndarray, white_cutoff: int = 220) -> np.ndarray:
    # A pixel is tissue-like if not close to pure white.
    return np.any(rgb < white_cutoff, axis=2)


def _estimate_patch_tissue_ratio(
    tissue_mask_thumb: np.ndarray,
    left: int,
    top: int,
    patch_size: int,
    full_w: int,
    full_h: int,
) -> float:
    th, tw = tissue_mask_thumb.shape
    x0 = int(left / full_w * tw)
    x1 = int((left + patch_size) / full_w * tw)
    y0 = int(top / full_h * th)
    y1 = int((top + patch_size) / full_h * th)
    x0 = max(0, min(x0, tw - 1))
    x1 = max(x0 + 1, min(x1, tw))
    y0 = max(0, min(y0, th - 1))
    y1 = max(y0 + 1, min(y1, th))
    roi = tissue_mask_thumb[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    return float(roi.mean())


def _assign_split(rows: List[Dict], seed: int, train_ratio: float) -> None:
    if not rows:
        return
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    n_train = int(round(len(rows) * train_ratio))
    train_set = set(idx[:n_train].tolist())
    for i, r in enumerate(rows):
        r["split"] = "train" if i in train_set else "val"


def cmd_patchify_brca1000(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    seed = int(cfg["seed"])
    set_seed(seed)
    rng = np.random.default_rng(seed)

    patchify_cfg = cfg.get("patchify", {})
    source_dir = Path(patchify_cfg["source_dir"])
    out_root = Path(patchify_cfg["output_root"])
    patch_size = int(patchify_cfg.get("patch_size", cfg.get("patch_size", 1000)))
    target_count = int(patchify_cfg.get("target_count", 100))
    n_per_slide = int(patchify_cfg.get("n_per_slide", 20))
    tissue_threshold = float(patchify_cfg.get("tissue_threshold", 0.6))
    white_threshold = float(patchify_cfg.get("white_threshold", 0.35))
    thumb_max_side = int(patchify_cfg.get("thumbnail_max_side", 2048))
    max_trials_per_slide = int(patchify_cfg.get("max_trials_per_slide", n_per_slide * 30))
    train_ratio = float(patchify_cfg.get("split_ratio_train", 0.8))
    cancer_type = str(cfg["cancer_type"])

    images_dir = out_root / "images"
    meta_dir = out_root / "meta"
    logs_dir = out_root / "logs"
    images_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_name = f"patchify_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logger(logs_dir / log_name)
    logger.info("start patchify source=%s out=%s", source_dir, out_root)

    Image.MAX_IMAGE_PIXELS = None
    source_files = sorted(source_dir.glob("*.png"))
    if not source_files:
        raise RuntimeError(f"No source PNG files under: {source_dir}")

    rng.shuffle(source_files)
    manifest_rows: List[Dict] = []
    summary_rows: List[Dict] = []

    for src in source_files:
        if len(manifest_rows) >= target_count:
            break

        selected_this_slide = 0
        candidates_this_slide = 0
        used_coords = set()

        try:
            with Image.open(src) as im:
                w, h = im.size
                if w < patch_size or h < patch_size:
                    summary_rows.append(
                        {
                            "source_image": src.name,
                            "n_patches_selected": 0,
                            "n_candidates": 0,
                            "tissue_coverage_est": 0.0,
                        }
                    )
                    continue

                thumb = im.convert("RGB")
                thumb.thumbnail((thumb_max_side, thumb_max_side))
                thumb_arr = np.array(thumb)
                tissue_mask = _build_tissue_mask(thumb_arr, white_cutoff=220)
                tissue_coverage_est = float(tissue_mask.mean())

                for _ in range(max_trials_per_slide):
                    if selected_this_slide >= n_per_slide or len(manifest_rows) >= target_count:
                        break
                    max_x = w - patch_size
                    max_y = h - patch_size
                    left = int(rng.integers(0, max_x + 1))
                    top = int(rng.integers(0, max_y + 1))
                    key = (left, top)
                    if key in used_coords:
                        continue
                    used_coords.add(key)
                    candidates_this_slide += 1

                    tissue_ratio_thumb = _estimate_patch_tissue_ratio(
                        tissue_mask,
                        left=left,
                        top=top,
                        patch_size=patch_size,
                        full_w=w,
                        full_h=h,
                    )
                    if tissue_ratio_thumb < tissue_threshold:
                        continue

                    patch = im.crop((left, top, left + patch_size, top + patch_size)).convert("RGB")
                    patch_arr = np.array(patch)
                    white_ratio = float(np.all(patch_arr > 220, axis=2).mean())
                    tissue_ratio = float(1.0 - white_ratio)

                    if white_ratio > white_threshold or tissue_ratio < tissue_threshold:
                        continue

                    patch_id = f"{src.stem}__x{left}__y{top}__sz{patch_size}"
                    patch_name = f"{patch_id}.png"
                    patch_path = images_dir / patch_name
                    patch.save(patch_path)

                    manifest_rows.append(
                        {
                            "patch_id": patch_id,
                            "cancer_type": cancer_type,
                            "source_image": src.name,
                            "image_path": str(patch_path),
                            "width": patch_size,
                            "height": patch_size,
                            "left": left,
                            "top": top,
                            "patch_size": patch_size,
                            "tissue_ratio": round(tissue_ratio, 6),
                            "split": "train",
                            "seed": seed,
                        }
                    )
                    selected_this_slide += 1

                summary_rows.append(
                    {
                        "source_image": src.name,
                        "n_patches_selected": selected_this_slide,
                        "n_candidates": candidates_this_slide,
                        "tissue_coverage_est": round(tissue_coverage_est, 6),
                    }
                )
                logger.info(
                    "slide=%s selected=%d candidates=%d tissue_coverage=%.4f total=%d",
                    src.name,
                    selected_this_slide,
                    candidates_this_slide,
                    tissue_coverage_est,
                    len(manifest_rows),
                )
        except Exception:
            logger.exception("patchify failed on slide=%s", src.name)

    _assign_split(manifest_rows, seed=seed, train_ratio=train_ratio)

    manifest_path = meta_dir / "patch_manifest.csv"
    summary_path = meta_dir / "source_summary.csv"
    pd.DataFrame(manifest_rows, columns=REQUIRED_PATCH_MANIFEST_COLS).to_csv(manifest_path, index=False)
    pd.DataFrame(summary_rows, columns=REQUIRED_SOURCE_SUMMARY_COLS).to_csv(summary_path, index=False)

    logger.info("done selected=%d target=%d manifest=%s", len(manifest_rows), target_count, manifest_path)
    print(f"[patchify-brca1000] selected={len(manifest_rows)} target={target_count}")
    print(f"[patchify-brca1000] manifest={manifest_path}")
    print(f"[patchify-brca1000] summary={summary_path}")


def cmd_patchify_brca1000_svs(args: argparse.Namespace) -> None:
    import openslide  # type: ignore

    cfg = load_yaml(Path(args.config))
    seed = int(cfg["seed"])
    set_seed(seed)
    rng = np.random.default_rng(seed)

    patchify_cfg = cfg.get("patchify", {})
    source_dir = Path(patchify_cfg["source_dir"])
    out_root = Path(patchify_cfg["output_root"])
    patch_size = int(patchify_cfg.get("patch_size", cfg.get("patch_size", 1000)))
    n_per_slide = int(patchify_cfg.get("n_per_slide", 20))
    target_slides = int(patchify_cfg.get("target_slides", 300))
    target_count = int(patchify_cfg.get("target_count", target_slides * n_per_slide))
    tissue_threshold = float(patchify_cfg.get("tissue_threshold", 0.6))
    white_threshold = float(patchify_cfg.get("white_threshold", 0.35))
    thumb_max_side = int(patchify_cfg.get("thumbnail_max_side", 2048))
    max_trials_per_slide = int(patchify_cfg.get("max_trials_per_slide", n_per_slide * 30))
    train_ratio = float(patchify_cfg.get("split_ratio_train", 0.8))
    svs_level = int(patchify_cfg.get("svs_level", 0))
    cancer_type = str(cfg["cancer_type"])

    images_dir = out_root / "images"
    meta_dir = out_root / "meta"
    logs_dir = out_root / "logs"
    images_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_name = f"patchify_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logger(logs_dir / log_name)
    logger.info("start patchify-svs source=%s out=%s", source_dir, out_root)

    source_files = sorted(source_dir.glob("*.svs"))
    if not source_files:
        raise RuntimeError(f"No SVS files under: {source_dir}")

    rng.shuffle(source_files)
    source_files = source_files[:target_slides]
    logger.info("selected_slides=%d target_count=%d", len(source_files), target_count)

    manifest_rows: List[Dict] = []
    summary_rows: List[Dict] = []

    for src in source_files:
        if len(manifest_rows) >= target_count:
            break

        selected_this_slide = 0
        candidates_this_slide = 0
        used_coords = set()

        try:
            slide = openslide.OpenSlide(str(src))
            try:
                w, h = slide.dimensions
                if w < patch_size or h < patch_size:
                    summary_rows.append(
                        {
                            "source_image": src.name,
                            "n_patches_selected": 0,
                            "n_candidates": 0,
                            "tissue_coverage_est": 0.0,
                            "read_level": svs_level,
                        }
                    )
                    continue

                thumb = slide.get_thumbnail((thumb_max_side, thumb_max_side)).convert("RGB")
                thumb_arr = np.array(thumb)
                tissue_mask = _build_tissue_mask(thumb_arr, white_cutoff=220)
                tissue_coverage_est = float(tissue_mask.mean())

                for _ in range(max_trials_per_slide):
                    if selected_this_slide >= n_per_slide or len(manifest_rows) >= target_count:
                        break
                    max_x = w - patch_size
                    max_y = h - patch_size
                    left = int(rng.integers(0, max_x + 1))
                    top = int(rng.integers(0, max_y + 1))
                    key = (left, top)
                    if key in used_coords:
                        continue
                    used_coords.add(key)
                    candidates_this_slide += 1

                    tissue_ratio_thumb = _estimate_patch_tissue_ratio(
                        tissue_mask,
                        left=left,
                        top=top,
                        patch_size=patch_size,
                        full_w=w,
                        full_h=h,
                    )
                    if tissue_ratio_thumb < tissue_threshold:
                        continue

                    patch = slide.read_region((left, top), svs_level, (patch_size, patch_size)).convert("RGB")
                    patch_arr = np.array(patch)
                    white_ratio = float(np.all(patch_arr > 220, axis=2).mean())
                    tissue_ratio = float(1.0 - white_ratio)
                    if white_ratio > white_threshold or tissue_ratio < tissue_threshold:
                        continue

                    patch_id = f"{src.stem}__x{left}__y{top}__sz{patch_size}__L{svs_level}"
                    patch_path = images_dir / f"{patch_id}.png"
                    patch.save(patch_path)

                    manifest_rows.append(
                        {
                            "patch_id": patch_id,
                            "cancer_type": cancer_type,
                            "source_image": src.name,
                            "image_path": str(patch_path),
                            "width": patch_size,
                            "height": patch_size,
                            "left": left,
                            "top": top,
                            "patch_size": patch_size,
                            "tissue_ratio": round(tissue_ratio, 6),
                            "split": "train",
                            "seed": seed,
                            "svs_level": svs_level,
                        }
                    )
                    selected_this_slide += 1

                summary_rows.append(
                    {
                        "source_image": src.name,
                        "n_patches_selected": selected_this_slide,
                        "n_candidates": candidates_this_slide,
                        "tissue_coverage_est": round(tissue_coverage_est, 6),
                        "read_level": svs_level,
                    }
                )
                logger.info(
                    "slide=%s selected=%d candidates=%d tissue_coverage=%.4f total=%d",
                    src.name,
                    selected_this_slide,
                    candidates_this_slide,
                    tissue_coverage_est,
                    len(manifest_rows),
                )
            finally:
                slide.close()
        except Exception:
            logger.exception("patchify-svs failed on slide=%s", src.name)

    _assign_split(manifest_rows, seed=seed, train_ratio=train_ratio)

    manifest_path = meta_dir / "patch_manifest.csv"
    summary_path = meta_dir / "source_summary.csv"
    pd.DataFrame(manifest_rows, columns=REQUIRED_PATCH_SVS_MANIFEST_COLS).to_csv(manifest_path, index=False)
    pd.DataFrame(
        summary_rows,
        columns=["source_image", "n_patches_selected", "n_candidates", "tissue_coverage_est", "read_level"],
    ).to_csv(summary_path, index=False)

    logger.info("done selected=%d target=%d manifest=%s", len(manifest_rows), target_count, manifest_path)
    print(f"[patchify-brca1000-svs] selected={len(manifest_rows)} target={target_count}")
    print(f"[patchify-brca1000-svs] manifest={manifest_path}")
    print(f"[patchify-brca1000-svs] summary={summary_path}")


def cmd_prepare_manifest(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    seed = int(cfg["seed"])
    set_seed(seed)

    data_root = Path(cfg["data_root"])
    cancer_type = str(cfg["cancer_type"])
    image_glob = data_root / cancer_type / "images" / "*.png"
    files = sorted(Path(p) for p in map(str, image_glob.parent.glob(image_glob.name)))

    if not files:
        raise RuntimeError(f"No PNG patches found under: {image_glob}")

    rng = np.random.default_rng(seed)
    idx = np.arange(len(files))
    rng.shuffle(idx)
    n_keep = min(int(args.limit), len(files))
    chosen = [files[i] for i in idx[:n_keep]]

    rows = []
    n_train = int(round(n_keep * 0.8))
    for i, fp in enumerate(chosen):
        with Image.open(fp) as im:
            w, h = im.size
        rows.append(
            {
                "patch_id": fp.stem,
                "cancer_type": cancer_type,
                "image_path": str(fp),
                "width": int(w),
                "height": int(h),
                "split": "train" if i < n_train else "val",
            }
        )

    manifest_path = Path(cfg["manifest_path"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=REQUIRED_MANIFEST_COLS).to_csv(manifest_path, index=False)
    print(f"[prepare-manifest] wrote {len(rows)} rows -> {manifest_path}")


def cmd_segment_nuclei(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    set_seed(int(cfg["seed"]))

    output_root = Path(cfg["output_root"])
    run_id = args.run_id or generate_run_id("segment")
    dirs = ensure_run_dirs(output_root, run_id)

    logger = setup_logger(dirs.logs / "segment.log")

    manifest = load_manifest(Path(cfg["manifest_path"]))
    backend = cfg.get("segmentation", {}).get("backend", "cellpose")
    allow_fallback = bool(cfg.get("segmentation", {}).get("allow_fallback", True))
    use_gpu = bool(cfg.get("segmentation", {}).get("gpu", False))
    diameter = cfg.get("segmentation", {}).get("diameter", None)
    model_type = cfg.get("segmentation", {}).get("model_type", None)
    pretrained_model = cfg.get("segmentation", {}).get("pretrained_model", None)
    num_workers = int(cfg.get("segmentation", {}).get("num_workers", 4))
    num_workers = max(1, num_workers)

    nuclei_rows: List[Dict] = []
    fail_rows: List[Dict] = []
    qc_rows: List[Dict] = []
    stats_rows: List[Dict] = []
    n_cellpose = 0
    n_simple = 0

    cellpose_ok = True
    cellpose_model = None
    infer_lock = threading.Lock()
    total_patches = len(manifest)
    t_all_start = time.perf_counter()
    if backend == "cellpose":
        try:
            import cellpose  # noqa: F401
            cellpose_model = _init_cellpose_model(
                use_gpu=use_gpu,
                model_type=model_type,
                pretrained_model=pretrained_model,
            )
        except Exception as e:
            if not allow_fallback:
                raise RuntimeError("Cellpose backend requested but not available") from e
            cellpose_ok = False
            logger.warning("Cellpose unavailable, fallback to simple segmentation")

    parallel_enabled = num_workers > 1
    logger.info(
        "segment setup backend=%s gpu=%s allow_fallback=%s num_workers=%d parallel_enabled=%s",
        backend,
        use_gpu,
        allow_fallback,
        num_workers,
        parallel_enabled,
    )

    if not parallel_enabled:
        for idx, row in manifest.iterrows():
            result = _segment_one_patch(
                row=row,
                idx=int(idx),
                total_patches=total_patches,
                backend=backend,
                cellpose_ok=cellpose_ok,
                allow_fallback=allow_fallback,
                use_gpu=use_gpu,
                diameter=diameter,
                cellpose_model=cellpose_model,
                model_type=model_type,
                pretrained_model=pretrained_model,
                infer_lock=infer_lock,
            )
            if result["ok"]:
                nuclei_rows.extend(result["rows"])
                qc_rows.append(result["qc_row"])
                stats_rows.append(result["stats_row"])
                if result["patch_backend"] == "cellpose":
                    n_cellpose += 1
                else:
                    n_simple += 1
                logger.info(
                    "patch %d/%d id=%s backend=%s cells=%d read=%.3fs infer=%.3fs post=%.3fs total=%.3fs",
                    result["idx"] + 1,
                    result["total"],
                    result["patch_id"],
                    result["patch_backend"],
                    len(result["rows"]),
                    result["t_read"],
                    result["t_infer"],
                    result["t_post"],
                    result["t_patch"],
                )
            else:
                fail_rows.append({"patch_id": result["patch_id"], "image_path": result["image_path"], "error": result["error"]})
                logger.error("segment failed for %s: %s", result["patch_id"], result["error"])
                logger.info(
                    "patch %d/%d id=%s backend=%s FAILED read=%.3fs infer=%.3fs post=%.3fs total=%.3fs",
                    result["idx"] + 1,
                    result["total"],
                    result["patch_id"],
                    result["patch_backend"],
                    result["t_read"],
                    result["t_infer"],
                    result["t_post"],
                    result["t_patch"],
                )
    else:
        iterator = manifest.iterrows()
        max_pending = max(num_workers * 4, num_workers + 1)
        pending = set()
        with ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="seg") as ex:
            while True:
                while len(pending) < max_pending:
                    try:
                        idx, row = next(iterator)
                    except StopIteration:
                        break
                    fut = ex.submit(
                        _segment_one_patch,
                        row=row,
                        idx=int(idx),
                        total_patches=total_patches,
                        backend=backend,
                        cellpose_ok=cellpose_ok,
                        allow_fallback=allow_fallback,
                        use_gpu=use_gpu,
                        diameter=diameter,
                        cellpose_model=cellpose_model,
                        model_type=model_type,
                        pretrained_model=pretrained_model,
                        infer_lock=infer_lock,
                    )
                    pending.add(fut)
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    result = fut.result()
                    if result["ok"]:
                        nuclei_rows.extend(result["rows"])
                        qc_rows.append(result["qc_row"])
                        stats_rows.append(result["stats_row"])
                        if result["patch_backend"] == "cellpose":
                            n_cellpose += 1
                        else:
                            n_simple += 1
                        logger.info(
                            "patch %d/%d id=%s backend=%s cells=%d read=%.3fs infer=%.3fs post=%.3fs total=%.3fs worker=%s",
                            result["idx"] + 1,
                            result["total"],
                            result["patch_id"],
                            result["patch_backend"],
                            len(result["rows"]),
                            result["t_read"],
                            result["t_infer"],
                            result["t_post"],
                            result["t_patch"],
                            result["stats_row"]["worker"],
                        )
                    else:
                        fail_rows.append({"patch_id": result["patch_id"], "image_path": result["image_path"], "error": result["error"]})
                        logger.error("segment failed for %s: %s", result["patch_id"], result["error"])
                        logger.info(
                            "patch %d/%d id=%s backend=%s FAILED read=%.3fs infer=%.3fs post=%.3fs total=%.3fs worker=%s",
                            result["idx"] + 1,
                            result["total"],
                            result["patch_id"],
                            result["patch_backend"],
                            result["t_read"],
                            result["t_infer"],
                            result["t_post"],
                            result["t_patch"],
                            result["worker"],
                        )

    nuclei_df = pd.DataFrame(nuclei_rows, columns=NUCLEI_OUTPUT_COLS)
    nuclei_path = dirs.predictions / "nuclei.csv"
    nuclei_df.to_csv(nuclei_path, index=False)

    fail_df = pd.DataFrame(fail_rows, columns=["patch_id", "image_path", "error"])
    fail_df.to_csv(dirs.meta / "segment_failures.csv", index=False)

    qc_df = pd.DataFrame(qc_rows, columns=["patch_id", "n_cells", "bad_x", "bad_y", "bad_r"])
    qc_df.to_csv(dirs.meta / "nuclei_qc.csv", index=False)
    stats_df = pd.DataFrame(
        stats_rows,
        columns=["patch_id", "worker", "backend", "n_cells", "read_s", "infer_s", "post_s", "total_s"],
    )
    stats_df.to_csv(dirs.meta / "segment_patch_stats.csv", index=False)

    logger.info(
        "nuclei rows=%d, failures=%d, backend_usage={cellpose:%d, simple:%d}, workers=%d, elapsed_total=%.3fs",
        len(nuclei_df),
        len(fail_df),
        n_cellpose,
        n_simple,
        num_workers,
        time.perf_counter() - t_all_start,
    )
    print(f"[segment-nuclei] run_id={run_id}")
    print(f"[segment-nuclei] nuclei={nuclei_path}")


def _resolve_model_type(cfg: Dict) -> str:
    return str(cfg.get("model", {}).get("type", "mlp")).strip().lower()


def _resolve_graph_k(cfg: Dict) -> int:
    graph_cfg = cfg.get("graph", {})
    if "k" in graph_cfg:
        return int(graph_cfg["k"])
    return int(cfg["neighbor"]["k"])


def _resolve_r_nuc_scale(cfg: Dict) -> float:
    scale = float(cfg.get("model", {}).get("r_nuc_scale", 10.0))
    return max(scale, 1e-6)


def _build_edges_from_knn(xy: torch.Tensor, knn: torch.Tensor, patch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if xy.shape[0] == 0 or knn.shape[1] == 0:
        empty = torch.zeros((0,), dtype=torch.long, device=xy.device)
        empty_feat = torch.zeros((0, 3), dtype=torch.float32, device=xy.device)
        return empty, empty, empty_feat

    edge_src = torch.arange(xy.shape[0], device=xy.device).unsqueeze(1).expand_as(knn).reshape(-1)
    edge_dst = knn.reshape(-1)

    dx = (xy[edge_src, 0] - xy[edge_dst, 0]) / float(patch_size)
    dy = (xy[edge_src, 1] - xy[edge_dst, 1]) / float(patch_size)
    d2 = dx * dx + dy * dy
    edge_feat = torch.stack([dx, dy, d2], dim=1)
    return edge_src, edge_dst, edge_feat


def _build_patch_sample(df_patch: pd.DataFrame, patch_size: int, k: int, r_nuc_scale: float, device: torch.device) -> Dict[str, torch.Tensor]:
    xy_np = df_patch[["x", "y"]].to_numpy(dtype=np.float32)
    r_np = df_patch["r_nuc"].to_numpy(dtype=np.float32)

    xy = torch.tensor(xy_np, dtype=torch.float32, device=device)
    r_nuc = torch.tensor(r_np, dtype=torch.float32, device=device)
    knn = build_knn_indices(xy, k)
    edge_src, edge_dst, edge_feat = _build_edges_from_knn(xy=xy, knn=knn, patch_size=patch_size)

    x_norm = xy[:, 0:1] / float(patch_size)
    y_norm = xy[:, 1:2] / float(patch_size)
    r_norm = (r_nuc / float(r_nuc_scale)).unsqueeze(1)
    feat = torch.cat([x_norm, y_norm, r_norm], dim=1)

    return {
        "xy": xy,
        "r_nuc": r_nuc,
        "feat": feat,
        "knn": knn,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_feat": edge_feat,
    }


def _move_patch_sample(sample: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    moved: Dict[str, torch.Tensor] = {}
    for k, v in sample.items():
        moved[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    return moved


def _concat_patch_samples(samples: List[Dict[str, torch.Tensor]], device: torch.device) -> Dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("_concat_patch_samples requires at least one sample")

    xy_list: List[torch.Tensor] = []
    r_nuc_list: List[torch.Tensor] = []
    feat_list: List[torch.Tensor] = []
    edge_src_list: List[torch.Tensor] = []
    edge_dst_list: List[torch.Tensor] = []
    edge_feat_list: List[torch.Tensor] = []

    node_offset = 0
    for s in samples:
        xy = s["xy"]
        r_nuc = s["r_nuc"]
        feat = s["feat"]
        edge_src = s["edge_src"]
        edge_dst = s["edge_dst"]
        edge_feat = s["edge_feat"]

        xy_list.append(xy)
        r_nuc_list.append(r_nuc)
        feat_list.append(feat)
        if edge_src.numel() > 0:
            edge_src_list.append(edge_src + node_offset)
            edge_dst_list.append(edge_dst + node_offset)
            edge_feat_list.append(edge_feat)
        node_offset += int(xy.shape[0])

    xy_cat = torch.cat(xy_list, dim=0).to(device, non_blocking=True)
    r_nuc_cat = torch.cat(r_nuc_list, dim=0).to(device, non_blocking=True)
    feat_cat = torch.cat(feat_list, dim=0).to(device, non_blocking=True)

    if edge_src_list:
        edge_src_cat = torch.cat(edge_src_list, dim=0).to(device, non_blocking=True)
        edge_dst_cat = torch.cat(edge_dst_list, dim=0).to(device, non_blocking=True)
        edge_feat_cat = torch.cat(edge_feat_list, dim=0).to(device, non_blocking=True)
    else:
        edge_src_cat = torch.zeros((0,), dtype=torch.long, device=device)
        edge_dst_cat = torch.zeros((0,), dtype=torch.long, device=device)
        edge_feat_cat = torch.zeros((0, 3), dtype=torch.float32, device=device)

    return {
        "xy": xy_cat,
        "r_nuc": r_nuc_cat,
        "feat": feat_cat,
        "edge_src": edge_src_cat,
        "edge_dst": edge_dst_cat,
        "edge_feat": edge_feat_cat,
    }


def cmd_train(args: argparse.Namespace) -> None:
    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    set_seed(int(cfg["seed"]))

    output_root = Path(cfg["output_root"])
    run_id = args.run_id or generate_run_id("train")
    dirs = ensure_run_dirs(output_root, run_id)

    logger = setup_logger(dirs.logs / "train.log")
    tb_writer = None
    if SummaryWriter is not None:
        tb_writer = SummaryWriter(log_dir=str(dirs.logs / "tensorboard"))
    else:
        logger.warning("tensorboard is unavailable; continue with file logging only")

    repo_root = Path(__file__).resolve().parents[2]
    write_run_meta(cfg, cfg_path, dirs, repo_root)

    nuclei_path = Path(args.nuclei_csv) if args.nuclei_csv else (dirs.predictions / "nuclei.csv")
    nuclei_df = load_nuclei(nuclei_path)

    train_df = nuclei_df.copy()
    if args.manifest_csv:
        manifest = load_manifest(Path(args.manifest_csv))
    else:
        manifest = load_manifest(Path(cfg["manifest_path"]))

    split_map = manifest.set_index("patch_id")["split"].to_dict()
    train_df["split"] = train_df["patch_id"].map(split_map).fillna("train")

    patch_size = int(cfg["patch_size"])
    k = _resolve_graph_k(cfg)
    r_nuc_scale = _resolve_r_nuc_scale(cfg)
    hidden_dim = int(cfg["model"]["hidden_dim"])
    model_type = _resolve_model_type(cfg)
    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"]["lr"])
    patch_batch_size = max(1, int(cfg.get("train", {}).get("patch_batch_size", 1)))
    early_stop_patience = int(cfg.get("train", {}).get("early_stop_patience", 0))
    early_stop_min_delta_rel = float(cfg.get("train", {}).get("early_stop_min_delta_rel", 0.0))
    early_stop_metric = str(cfg.get("train", {}).get("early_stop_metric", "loss_total")).strip()

    z_max = float(cfg["geom"]["z_max"])
    alpha = float(cfg["geom"]["alpha"])
    beta = float(cfg["geom"]["beta"])

    lambda_contact = float(cfg.get("loss", {}).get("lambda_contact", cfg["loss"].get("lambda_overlap", 1.0)))
    lambda_gap = float(cfg.get("loss", {}).get("lambda_gap", 1.0))
    contact_margin = float(cfg.get("loss", {}).get("contact_margin", 2.0))
    lambda_smooth = float(cfg["loss"]["lambda_smooth"])
    lambda_reg = float(cfg.get("loss", {}).get("lambda_reg", 0.0))
    lambda_z_center = float(cfg.get("reg", {}).get("lambda_z_center", 0.0))
    lambda_R_var = float(cfg.get("reg", {}).get("lambda_R_var", 0.0))
    lambda_R_mean = float(cfg.get("reg", {}).get("lambda_R_mean", 1.0))
    rho0 = float(cfg.get("reg", {}).get("rho0", 1.9))
    precompute_samples = bool(cfg.get("train", {}).get("precompute_samples", True))

    device = torch.device("cuda" if torch.cuda.is_available() and bool(cfg.get("train", {}).get("use_cuda", True)) else "cpu")

    if model_type == "graphsage":
        num_layers = int(cfg.get("model", {}).get("num_layers", 3))
        dropout = float(cfg.get("model", {}).get("dropout", 0.1))
        self_loop = bool(cfg.get("graph", {}).get("self_loop", True))
        model = GraphSAGEPredictor(
            in_dim=3,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            edge_dim=3,
            self_loop=self_loop,
        ).to(device)
    elif model_type == "mlp":
        model = SharedMLP(hidden_dim=hidden_dim).to(device)
    else:
        raise ValueError(f"Unsupported model.type={model_type}, expected one of: mlp, graphsage")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if early_stop_metric not in {"loss_total", "loss_contact"}:
        raise ValueError("train.early_stop_metric must be one of: loss_total, loss_contact")

    logger.info(
        "train setup model=%s hidden_dim=%d k=%d r_nuc_scale=%.4f device=%s contact_margin=%.4f lambda_gap=%.4f rho0=%.4f precompute_samples=%s patch_batch_size=%d early_stop_patience=%d early_stop_min_delta_rel=%.6f early_stop_metric=%s",
        model_type,
        hidden_dim,
        k,
        r_nuc_scale,
        device,
        contact_margin,
        lambda_gap,
        rho0,
        precompute_samples,
        patch_batch_size,
        early_stop_patience,
        early_stop_min_delta_rel,
        early_stop_metric,
    )

    train_patch_ids = sorted(train_df.loc[train_df["split"] == "train", "patch_id"].unique().tolist())
    if not train_patch_ids:
        train_patch_ids = sorted(train_df["patch_id"].unique().tolist())

    patch_df_map = {
        str(pid): df.reset_index(drop=True) for pid, df in train_df.groupby("patch_id", sort=False)
    }
    train_patch_ids = [pid for pid in train_patch_ids if pid in patch_df_map and len(patch_df_map[pid]) >= 2]
    if not train_patch_ids:
        raise RuntimeError("No valid training patches with >=2 nuclei after filtering")

    sample_cache_cpu: Dict[str, Dict[str, torch.Tensor]] = {}
    if precompute_samples:
        t_pre = time.perf_counter()
        cpu_device = torch.device("cpu")
        for patch_id in train_patch_ids:
            sample_cache_cpu[patch_id] = _build_patch_sample(
                patch_df_map[patch_id],
                patch_size=patch_size,
                k=k,
                r_nuc_scale=r_nuc_scale,
                device=cpu_device,
            )
        logger.info(
            "precomputed patch samples on cpu: n_patches=%d elapsed=%.3fs",
            len(sample_cache_cpu),
            time.perf_counter() - t_pre,
        )

    # Save one representative train sample cache with fixed keys.
    if precompute_samples:
        sample = sample_cache_cpu[train_patch_ids[0]]
    else:
        sample = _build_patch_sample(
            patch_df_map[train_patch_ids[0]],
            patch_size=patch_size,
            k=k,
            r_nuc_scale=r_nuc_scale,
            device=device,
        )
    np.savez(
        dirs.predictions / "train_sample.npz",
        xy=sample["xy"].detach().cpu().numpy(),
        r_nuc=sample["r_nuc"].detach().cpu().numpy(),
        knn_index=sample["knn"].detach().cpu().numpy(),
    )

    metric_rows = []
    best_loss = float("inf")
    best_stop_metric = float("inf")
    no_improve_count = 0

    for epoch in range(1, epochs + 1):
        model.train()

        total_losses = []
        contact_losses = []
        contact_overlap_term_losses = []
        contact_gap_term_losses = []
        overlap_losses = []
        smooth_losses = []
        reg_losses = []
        mean_z_list = []
        std_z_list = []
        mean_ratio_list = []
        std_ratio_list = []
        mean_overlap_list = []

        random.shuffle(train_patch_ids)
        for b_start in range(0, len(train_patch_ids), patch_batch_size):
            patch_batch_ids = train_patch_ids[b_start:b_start + patch_batch_size]
            if precompute_samples:
                batch_samples = [sample_cache_cpu[pid] for pid in patch_batch_ids]
                s = _concat_patch_samples(batch_samples, device=device)
            else:
                batch_samples = [
                    _build_patch_sample(
                        patch_df_map[pid],
                        patch_size=patch_size,
                        k=k,
                        r_nuc_scale=r_nuc_scale,
                        device=torch.device("cpu"),
                    )
                    for pid in patch_batch_ids
                ]
                s = _concat_patch_samples(batch_samples, device=device)
            raw = model(s["feat"], s["edge_src"], s["edge_dst"], s["edge_feat"])
            z, R = map_geometry(raw, s["r_nuc"], z_max=z_max, alpha=alpha, beta=beta)

            loss_contact, loss_overlap_term, loss_gap_term, loss_smooth = contact_band_terms_from_edges(
                s["xy"],
                z,
                R,
                s["edge_src"],
                s["edge_dst"],
                margin=contact_margin,
                lambda_gap=lambda_gap,
            )
            ratio = R / (s["r_nuc"] + 1e-8)
            loss_z_center = ((z / max(z_max, 1e-8) - 0.5) ** 2).mean()
            loss_R_var = torch.exp(-torch.var(ratio, unbiased=False))
            loss_R_mean = (ratio.mean() - rho0) ** 2
            loss_reg = lambda_z_center * loss_z_center + lambda_R_var * loss_R_var + lambda_R_mean * loss_R_mean
            loss_total = lambda_contact * loss_contact + lambda_smooth * loss_smooth + lambda_reg * loss_reg

            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()

            contact_losses.append(float(loss_contact.detach().cpu().item()))
            contact_overlap_term_losses.append(float(loss_overlap_term.detach().cpu().item()))
            contact_gap_term_losses.append(float(loss_gap_term.detach().cpu().item()))
            overlap_losses.append(float(loss_overlap_term.detach().cpu().item()))
            total_losses.append(float(loss_total.detach().cpu().item()))
            smooth_losses.append(float(loss_smooth.detach().cpu().item()))
            reg_losses.append(float(loss_reg.detach().cpu().item()))
            mean_z_list.append(float(z.mean().detach().cpu().item()))
            std_z_list.append(float(z.std(unbiased=False).detach().cpu().item()))
            mean_ratio_list.append(float(ratio.mean().detach().cpu().item()))
            std_ratio_list.append(float(ratio.std(unbiased=False).detach().cpu().item()))
            mean_overlap_list.append(float(loss_overlap_term.detach().cpu().item()))

        if not total_losses:
            raise RuntimeError("No valid training patches with >=2 nuclei")

        epoch_metrics = {
            "epoch": epoch,
            "loss_total": float(np.mean(total_losses)),
            "loss_contact": float(np.mean(contact_losses)),
            "loss_contact_overlap_term": float(np.mean(contact_overlap_term_losses)),
            "loss_contact_gap_term": float(np.mean(contact_gap_term_losses)),
            "loss_overlap": float(np.mean(overlap_losses)),
            "loss_smooth": float(np.mean(smooth_losses)),
            "mean_overlap": float(np.mean(mean_overlap_list)),
            "mean_z": float(np.mean(mean_z_list)),
            "std_z": float(np.mean(std_z_list)),
            "mean_R_ratio": float(np.mean(mean_ratio_list)),
            "std_R_ratio": float(np.mean(std_ratio_list)),
        }
        metric_rows.append(epoch_metrics)

        if tb_writer is not None:
            tb_writer.add_scalar("train/loss_contact", epoch_metrics["loss_contact"], epoch)
            tb_writer.add_scalar("train/loss_contact_overlap_term", epoch_metrics["loss_contact_overlap_term"], epoch)
            tb_writer.add_scalar("train/loss_contact_gap_term", epoch_metrics["loss_contact_gap_term"], epoch)
            tb_writer.add_scalar("train/loss_total", epoch_metrics["loss_total"], epoch)
            tb_writer.add_scalar("train/loss_overlap", epoch_metrics["loss_overlap"], epoch)
            tb_writer.add_scalar("train/loss_smooth", epoch_metrics["loss_smooth"], epoch)
            tb_writer.add_scalar("train/loss_reg", float(np.mean(reg_losses)), epoch)

        logger.info(
            "epoch=%d total=%.6f contact=%.6f overlap_term=%.6f gap_term=%.6f smooth=%.6f mean_z=%.4f mean_R_ratio=%.4f std_R_ratio=%.4f",
            epoch,
            epoch_metrics["loss_total"],
            epoch_metrics["loss_contact"],
            epoch_metrics["loss_contact_overlap_term"],
            epoch_metrics["loss_contact_gap_term"],
            epoch_metrics["loss_smooth"],
            epoch_metrics["mean_z"],
            epoch_metrics["mean_R_ratio"],
            epoch_metrics["std_R_ratio"],
        )

        ckpt_last = dirs.checkpoints / "model_last.pt"
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, ckpt_last)

        if epoch_metrics["loss_total"] < best_loss:
            best_loss = epoch_metrics["loss_total"]
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, dirs.checkpoints / "model_best.pt")

        current_stop_metric = float(epoch_metrics[early_stop_metric])
        if math.isinf(best_stop_metric):
            best_stop_metric = current_stop_metric
            no_improve_count = 0
        else:
            rel_improve = (best_stop_metric - current_stop_metric) / max(abs(best_stop_metric), 1e-12)
            if current_stop_metric < best_stop_metric and rel_improve > early_stop_min_delta_rel:
                best_stop_metric = current_stop_metric
                no_improve_count = 0
            else:
                no_improve_count += 1

        if early_stop_patience > 0 and no_improve_count >= early_stop_patience:
            logger.info(
                "early stop at epoch=%d metric=%s best=%.6f current=%.6f no_improve_count=%d patience=%d min_delta_rel=%.6f",
                epoch,
                early_stop_metric,
                best_stop_metric,
                current_stop_metric,
                no_improve_count,
                early_stop_patience,
                early_stop_min_delta_rel,
            )
            break

    if tb_writer is not None:
        tb_writer.flush()
        tb_writer.close()

    metrics_df = pd.DataFrame(metric_rows, columns=REQUIRED_METRIC_COLS)
    metrics_df.to_csv(dirs.predictions / "metrics.csv", index=False)

    print(f"[train] run_id={run_id}")
    print(f"[train] metrics={dirs.predictions / 'metrics.csv'}")


def _predict_from_model(cfg: Dict, model: nn.Module, nuclei_df: pd.DataFrame, device: torch.device) -> pd.DataFrame:
    patch_size = int(cfg["patch_size"])
    k = _resolve_graph_k(cfg)
    r_nuc_scale = _resolve_r_nuc_scale(cfg)
    z_max = float(cfg["geom"]["z_max"])
    alpha = float(cfg["geom"]["alpha"])
    beta = float(cfg["geom"]["beta"])

    rows = []
    model.eval()
    with torch.no_grad():
        for patch_id, df_patch in nuclei_df.groupby("patch_id"):
            s = _build_patch_sample(df_patch.reset_index(drop=True), patch_size=patch_size, k=k, r_nuc_scale=r_nuc_scale, device=device)
            raw = model(s["feat"], s["edge_src"], s["edge_dst"], s["edge_feat"])
            z, R = map_geometry(raw, s["r_nuc"], z_max=z_max, alpha=alpha, beta=beta)
            ratio = R / (s["r_nuc"] + 1e-8)

            for i, (_, row) in enumerate(df_patch.iterrows()):
                rows.append(
                    {
                        "patch_id": str(patch_id),
                        "cell_id": int(row["cell_id"]),
                        "x": float(row["x"]),
                        "y": float(row["y"]),
                        "z": float(z[i].cpu().item()),
                        "r_nuc": float(row["r_nuc"]),
                        "R": float(R[i].cpu().item()),
                        "R_ratio": float(ratio[i].cpu().item()),
                    }
                )
    return pd.DataFrame(rows, columns=REQUIRED_PRED_COLS)


def cmd_export_csv(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    output_root = Path(cfg["output_root"])
    run_id = args.run_id
    if not run_id:
        raise ValueError("--run-id is required for export-csv")
    dirs = ensure_run_dirs(output_root, run_id)

    nuclei_path = Path(args.nuclei_csv) if args.nuclei_csv else (dirs.predictions / "nuclei.csv")
    nuclei_df = load_nuclei(nuclei_path)

    ckpt_path = Path(args.ckpt) if args.ckpt else (dirs.checkpoints / "model_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() and bool(cfg.get("train", {}).get("use_cuda", True)) else "cpu")
    hidden_dim = int(cfg["model"]["hidden_dim"])
    model_type = _resolve_model_type(cfg)

    if model_type == "graphsage":
        num_layers = int(cfg.get("model", {}).get("num_layers", 3))
        dropout = float(cfg.get("model", {}).get("dropout", 0.1))
        self_loop = bool(cfg.get("graph", {}).get("self_loop", True))
        model = GraphSAGEPredictor(
            in_dim=3,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            edge_dim=3,
            self_loop=self_loop,
        ).to(device)
    elif model_type == "mlp":
        model = SharedMLP(hidden_dim=hidden_dim).to(device)
    else:
        raise ValueError(f"Unsupported model.type={model_type}, expected one of: mlp, graphsage")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])

    pred_df = _predict_from_model(cfg, model, nuclei_df, device)
    pred_path = dirs.predictions / "pred_cells.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"[export-csv] run_id={run_id}")
    print(f"[export-csv] pred={pred_path}")


def _calc_mean_overlap(df: pd.DataFrame, k: int, use_pred: bool = True, cfg: Optional[Dict] = None) -> float:
    all_means = []
    for _, g in df.groupby("patch_id"):
        if len(g) < 2:
            continue
        xy = torch.tensor(g[["x", "y"]].to_numpy(dtype=np.float32), dtype=torch.float32)
        knn = build_knn_indices(xy, k)

        if use_pred:
            z = torch.tensor(g["z"].to_numpy(dtype=np.float32), dtype=torch.float32)
            R = torch.tensor(g["R"].to_numpy(dtype=np.float32), dtype=torch.float32)
        else:
            assert cfg is not None
            z_const = float(cfg["geom"]["z_max"]) * 0.5
            ratio_const = (float(cfg["geom"]["alpha"]) + float(cfg["geom"]["beta"])) * 0.5
            z = torch.full((len(g),), z_const, dtype=torch.float32)
            r_nuc = torch.tensor(g["r_nuc"].to_numpy(dtype=np.float32), dtype=torch.float32)
            R = r_nuc * ratio_const

        overlap, _ = pairwise_terms(xy, z, R, knn)
        all_means.append(float(overlap.item()))
    if not all_means:
        return 0.0
    return float(np.mean(all_means))


def _load_pred(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"prediction not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_PRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"predictions missing columns: {missing}")
    return df


def _read_unique_patch_ids_csv(path: Path, patch_col: str = "patch_id") -> set:
    ids = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if patch_col not in (reader.fieldnames or []):
            raise ValueError(f"{path} missing column: {patch_col}")
        for row in reader:
            ids.add(str(row[patch_col]))
    return ids


def _load_pred_subset_chunked(path: Path, patch_ids: List[str], chunksize: int = 200000) -> pd.DataFrame:
    patch_set = set(patch_ids)
    if not patch_set:
        return pd.DataFrame(columns=REQUIRED_PRED_COLS)
    usecols = REQUIRED_PRED_COLS
    dtypes = {
        "patch_id": "string",
        "cell_id": "int64",
        "x": "float32",
        "y": "float32",
        "z": "float32",
        "r_nuc": "float32",
        "R": "float32",
        "R_ratio": "float32",
    }
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, dtype=dtypes, chunksize=chunksize):
        sub = chunk[chunk["patch_id"].isin(patch_set)]
        if not sub.empty:
            parts.append(sub)
    if not parts:
        return pd.DataFrame(columns=REQUIRED_PRED_COLS)
    return pd.concat(parts, ignore_index=True)


def _load_nuclei_subset_chunked(path: Path, patch_ids: List[str], chunksize: int = 200000) -> pd.DataFrame:
    patch_set = set(patch_ids)
    if not patch_set:
        return pd.DataFrame(columns=REQUIRED_NUCLEI_COLS)
    usecols = REQUIRED_NUCLEI_COLS
    dtypes = {
        "patch_id": "string",
        "cell_id": "int64",
        "x": "float32",
        "y": "float32",
        "area": "float32",
        "r_nuc": "float32",
    }
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, dtype=dtypes, chunksize=chunksize):
        sub = chunk[chunk["patch_id"].isin(patch_set)]
        if not sub.empty:
            parts.append(sub)
    if not parts:
        return pd.DataFrame(columns=REQUIRED_NUCLEI_COLS)
    return pd.concat(parts, ignore_index=True)


def _calc_patch_mean_overlap_local(df_patch: pd.DataFrame, k: int) -> float:
    if len(df_patch) < 2:
        return 0.0
    xy = torch.tensor(df_patch[["x", "y"]].to_numpy(dtype=np.float32), dtype=torch.float32)
    z = torch.tensor(df_patch["z"].to_numpy(dtype=np.float32), dtype=torch.float32)
    R = torch.tensor(df_patch["R"].to_numpy(dtype=np.float32), dtype=torch.float32)
    knn = build_knn_indices(xy, k=k)
    overlap, _ = pairwise_terms(xy, z, R, knn)
    return float(overlap.item())


def _make_cellpose_overlay(image_rgb: np.ndarray, masks: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    if masks.shape[:2] != image_rgb.shape[:2]:
        raise ValueError("mask and image shape mismatch for overlay")
    out = image_rgb.astype(np.float32).copy()
    ids = np.unique(masks)
    ids = ids[ids > 0]
    for cid in ids:
        yy, xx = np.where(masks == cid)
        if yy.size == 0:
            continue
        # Deterministic pseudo-random color per cell id.
        color = np.array(
            [
                64 + (37 * int(cid)) % 192,
                64 + (73 * int(cid)) % 192,
                64 + (109 * int(cid)) % 192,
            ],
            dtype=np.float32,
        )
        out[yy, xx] = (1.0 - alpha) * out[yy, xx] + alpha * color

    # Draw boundaries in red to keep contours clear.
    h, w = masks.shape
    b = np.zeros_like(masks, dtype=bool)
    b[1:, :] |= masks[1:, :] != masks[:-1, :]
    b[:-1, :] |= masks[:-1, :] != masks[1:, :]
    b[:, 1:] |= masks[:, 1:] != masks[:, :-1]
    b[:, :-1] |= masks[:, :-1] != masks[:, 1:]
    b &= masks > 0
    out[b] = np.array([255.0, 32.0, 32.0], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_nuclei_overlay_from_rows(
    image_rgb: np.ndarray,
    df_cells: pd.DataFrame,
    swap_xy: bool = True,
    flip_x: bool = False,
    flip_y: bool = False,
) -> np.ndarray:
    base = Image.fromarray(image_rgb.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(base, mode="RGBA")
    h, w = image_rgb.shape[:2]

    if "cell_id" in df_cells.columns:
        id_vals = df_cells["cell_id"].to_numpy()
    else:
        id_vals = np.arange(len(df_cells), dtype=np.int32)

    x_vals = df_cells["x"].to_numpy(dtype=np.float32)
    y_vals = df_cells["y"].to_numpy(dtype=np.float32)
    r_vals = df_cells["r_nuc"].to_numpy(dtype=np.float32)

    for i in range(len(df_cells)):
        cid = int(id_vals[i])
        if swap_xy:
            x = float(y_vals[i])
            y = float(x_vals[i])
        else:
            x = float(x_vals[i])
            y = float(y_vals[i])
        if flip_x:
            x = float((w - 1) - x)
        if flip_y:
            y = float((h - 1) - y)
        r = float(max(r_vals[i], 1.0))
        color = (
            int(64 + (37 * cid) % 192),
            int(64 + (73 * cid) % 192),
            int(64 + (109 * cid) % 192),
            70,
        )
        edge = (255, 40, 40, 220)
        box = (x - r, y - r, x + r, y + r)
        draw.ellipse(box, fill=color, outline=edge, width=2)
        draw.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=(255, 255, 0, 255))

    return np.array(base, dtype=np.uint8)


def _render_scene3d_html(
    df_patch: pd.DataFrame,
    out_html: Path,
    patch_id: str,
    color_by: str,
    color_scale: str,
    point_size: float,
    sphere_opacity: float,
    max_spheres: int,
    seed: int,
    marker_size_mode: str,
    camera_projection: str,
    sphere_render_mode: str,
    sphere_mesh_resolution: int,
) -> Tuple[int, int]:
    try:
        import plotly.graph_objects as go  # type: ignore
    except Exception as e:
        raise RuntimeError("plotly is required for visualize-3d") from e

    n_total = len(df_patch)
    df_show = df_patch.copy()
    if n_total > max_spheres:
        rng = np.random.default_rng(seed + (_stable_int_from_str(patch_id) % 100000))
        choose = rng.choice(n_total, size=max_spheres, replace=False)
        df_show = df_show.iloc[np.sort(choose)].reset_index(drop=True)

    x = df_show["x"].to_numpy(dtype=np.float32)
    y = df_show["y"].to_numpy(dtype=np.float32)
    z = df_show["z"].to_numpy(dtype=np.float32)
    R = df_show["R"].to_numpy(dtype=np.float32)
    rr = df_show["R_ratio"].to_numpy(dtype=np.float32)

    c = rr if color_by == "R_ratio" else z
    c_title = "R_ratio" if color_by == "R_ratio" else "z"
    # Softer, publication-friendly default gradient for cell visualization.
    soft_cell_blue = [
        [0.00, "#e8f1fb"],
        [0.20, "#d6e6f7"],
        [0.40, "#c1d8f0"],
        [0.60, "#a9c7e6"],
        [0.80, "#90b4d9"],
        [1.00, "#769fcc"],
    ]
    allowed_scales = {"viridis", "cividis", "plasma", "inferno", "magma", "turbo", "blues", "cell_soft_blue"}
    color_scale_key = str(color_scale).strip().lower()
    if color_scale_key not in allowed_scales:
        color_scale_key = "cell_soft_blue"
    colorscale_value = soft_cell_blue if color_scale_key == "cell_soft_blue" else color_scale_key.capitalize()
    marker_size = float(max(point_size, 1.0))
    proj = camera_projection if camera_projection in {"orthographic", "perspective"} else "orthographic"

    sphere_render_mode = sphere_render_mode.strip().lower()
    if sphere_render_mode not in {"mesh", "points"}:
        sphere_render_mode = "mesh"

    if sphere_render_mode == "mesh":
        n_lon = int(max(6, sphere_mesh_resolution))
        n_lat = int(max(4, round(sphere_mesh_resolution * 0.75)))
        lon = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False, dtype=np.float32)
        lat = np.linspace(0.0, np.pi, n_lat + 1, dtype=np.float32)
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        ux = (np.sin(lat_grid) * np.cos(lon_grid)).reshape(-1)
        uy = (np.sin(lat_grid) * np.sin(lon_grid)).reshape(-1)
        uz = np.cos(lat_grid).reshape(-1)
        n_base = ux.shape[0]

        tri_i: List[int] = []
        tri_j: List[int] = []
        tri_k: List[int] = []
        for a in range(n_lat):
            row0 = a * n_lon
            row1 = (a + 1) * n_lon
            for b in range(n_lon):
                b1 = (b + 1) % n_lon
                v00 = row0 + b
                v01 = row0 + b1
                v10 = row1 + b
                v11 = row1 + b1
                tri_i.extend([v00, v00])
                tri_j.extend([v10, v11])
                tri_k.extend([v11, v01])
        tri_i_np = np.asarray(tri_i, dtype=np.int32)
        tri_j_np = np.asarray(tri_j, dtype=np.int32)
        tri_k_np = np.asarray(tri_k, dtype=np.int32)

        x_all: List[np.ndarray] = []
        y_all: List[np.ndarray] = []
        z_all: List[np.ndarray] = []
        c_all: List[np.ndarray] = []
        i_all: List[np.ndarray] = []
        j_all: List[np.ndarray] = []
        k_all: List[np.ndarray] = []

        for idx in range(len(x)):
            rr_local = float(max(R[idx], 1e-6))
            offset = idx * n_base
            x_all.append((x[idx] + rr_local * ux).astype(np.float32))
            y_all.append((y[idx] + rr_local * uy).astype(np.float32))
            z_all.append((z[idx] + rr_local * uz).astype(np.float32))
            c_all.append(np.full((n_base,), float(c[idx]), dtype=np.float32))
            i_all.append(tri_i_np + offset)
            j_all.append(tri_j_np + offset)
            k_all.append(tri_k_np + offset)

        fig = go.Figure(
            data=[
                go.Mesh3d(
                    x=np.concatenate(x_all),
                    y=np.concatenate(y_all),
                    z=np.concatenate(z_all),
                    i=np.concatenate(i_all),
                    j=np.concatenate(j_all),
                    k=np.concatenate(k_all),
                    intensity=np.concatenate(c_all),
                    colorscale=colorscale_value,
                    opacity=float(sphere_opacity),
                    colorbar=dict(title=c_title),
                    flatshading=False,
                    hoverinfo="skip",
                )
            ]
        )
    else:
        if marker_size_mode == "radius_scaled":
            r_scale = np.percentile(R, 90) if R.size > 0 else 1.0
            r_scale = float(max(r_scale, 1e-6))
            marker_size = np.clip((R / r_scale) * point_size, 2.0, point_size * 2.5)
        fig = go.Figure(
            data=[
                go.Scatter3d(
                    x=x,
                    y=y,
                    z=z,
                    mode="markers",
                    marker=dict(
                        size=marker_size,
                        color=c,
                        colorscale=colorscale_value,
                        opacity=float(sphere_opacity),
                        colorbar=dict(title=c_title),
                    ),
                    text=[f"cell_id={int(v)}" for v in df_show["cell_id"].to_numpy()],
                    hovertemplate="x=%{x:.1f}<br>y=%{y:.1f}<br>z=%{z:.2f}<extra></extra>",
                )
            ]
        )
    fig.update_layout(
        title=f"Pseudo-3D Cells: {patch_id}",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            aspectmode="data",
            camera=dict(projection=dict(type=proj)),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    fig.write_html(str(out_html), include_plotlyjs="cdn", full_html=True)
    return len(df_show), n_total


def _write_panel_html(panel_path: Path, patch_id: str) -> None:
    content = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(patch_id)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 16px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    img {{ width: 100%; border: 1px solid #ddd; }}
    iframe {{ width: 100%; height: 600px; border: 1px solid #ddd; }}
    .wide {{ grid-column: 1 / span 2; }}
  </style>
</head>
<body>
  <h2>{html.escape(patch_id)}</h2>
  <div class="grid">
    <div>
      <h3>Raw Patch</h3>
      <img src="raw.png" alt="raw" />
    </div>
    <div>
      <h3>Nuclei Mask + Points</h3>
      <img src="nuclei_mask_points.png" alt="nuclei mask points" />
    </div>
    <div class="wide">
      <h3>Predicted 3D Scene</h3>
      <iframe src="scene3d.html"></iframe>
    </div>
  </div>
</body>
</html>
"""
    panel_path.write_text(content, encoding="utf-8")


def _write_index_html(index_path: Path, rows: List[Dict], run_id: str) -> None:
    cards = []
    for r in rows:
        patch_id = html.escape(str(r["patch_id"]))
        rel = html.escape(str(r["rel_dir"]))
        status = html.escape(str(r.get("status", "ok")))
        n_cells = html.escape(str(r.get("n_cells", "")))
        mean_z = html.escape(str(r.get("mean_z", "")))
        std_z = html.escape(str(r.get("std_z", "")))
        mean_rr = html.escape(str(r.get("mean_R_ratio", "")))
        mean_overlap = html.escape(str(r.get("mean_overlap_local", "")))
        mask_source = html.escape(str(r.get("mask_source", "")))
        cards.append(
            f"""
<div class="card">
  <a href="{rel}/panel.html"><img src="{rel}/raw.png" alt="{patch_id}" /></a>
  <div class="meta">
    <div><b>{patch_id}</b></div>
    <div>status={status}</div>
    <div>n_cells={n_cells} mean_z={mean_z} std_z={std_z}</div>
    <div>mean_R_ratio={mean_rr} mean_overlap_local={mean_overlap}</div>
    <div>mask_source={mask_source}</div>
    <div><a href="{rel}/panel.html">open panel</a></div>
  </div>
</div>
"""
        )
    content = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Neural3DRecon Visualizations - {html.escape(run_id)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 16px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }}
    .card {{ border: 1px solid #ddd; border-radius: 8px; overflow: hidden; background: #fff; }}
    .card img {{ width: 100%; display: block; }}
    .meta {{ padding: 10px; font-size: 13px; line-height: 1.4; }}
  </style>
</head>
<body>
  <h2>Neural3DRecon Visualization Index ({html.escape(run_id)})</h2>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    index_path.write_text(content, encoding="utf-8")


def cmd_visualize_3d(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    output_root = Path(cfg["output_root"])
    run_id = args.run_id
    if not run_id:
        raise ValueError("--run-id is required for visualize-3d")
    dirs = ensure_run_dirs(output_root, run_id)
    viz_root = dirs.run_root / "Visualizations"
    viz_root.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(dirs.logs / "visualize.log")

    pred_path = Path(args.pred_csv) if args.pred_csv else (dirs.predictions / "pred_cells.csv")
    manifest_path = Path(args.manifest_csv) if args.manifest_csv else Path(cfg["manifest_path"])
    nuclei_path = Path(args.nuclei_csv) if args.nuclei_csv else None

    manifest_df = load_manifest(manifest_path)
    vis_cfg = cfg.get("visualization", {})
    seed = int(vis_cfg.get("seed", cfg.get("seed", 42)))
    limit = int(args.limit) if args.limit is not None else int(vis_cfg.get("limit", 20))
    point_size = float(vis_cfg.get("point_size", 10.0))
    marker_size_mode = str(vis_cfg.get("marker_size_mode", "fixed")).strip().lower()
    camera_projection = str(vis_cfg.get("camera_projection", "orthographic")).strip().lower()
    sphere_render_mode = str(vis_cfg.get("sphere_render_mode", "mesh")).strip().lower()
    sphere_mesh_resolution = int(vis_cfg.get("sphere_mesh_resolution", 10))
    sphere_opacity = float(vis_cfg.get("sphere_opacity", 0.75))
    color_by = str(vis_cfg.get("color_by", "R_ratio"))
    if color_by not in {"R_ratio", "z"}:
        color_by = "R_ratio"
    color_scale = str(vis_cfg.get("color_scale", "cell_soft_blue"))
    mask_mode = str(vis_cfg.get("mask_mode", "existing_nuclei_disk")).strip().lower()
    overlay_on_raw = bool(vis_cfg.get("overlay_on_raw", False))
    overlay_swap_xy = bool(vis_cfg.get("overlay_swap_xy", False))
    overlay_flip_x = bool(vis_cfg.get("overlay_flip_x", False))
    overlay_flip_y = bool(vis_cfg.get("overlay_flip_y", False))
    max_spheres = int(vis_cfg.get("max_spheres", 400))
    k = _resolve_graph_k(cfg)
    read_chunksize = int(vis_cfg.get("read_chunksize", 200000))
    if mask_mode != "existing_nuclei_disk":
        raise ValueError(
            f"visualization.mask_mode={mask_mode} is not supported in this run. "
            "Use mask_mode=existing_nuclei_disk (no Cellpose rerun)."
        )
    if overlay_on_raw:
        logger.warning("visualization.overlay_on_raw=true ignored; this mode always renders mask+points as standalone image.")

    manifest_map = manifest_df.set_index("patch_id")
    logger.info("scan prediction patch ids from %s", pred_path)
    pred_patch_set = _read_unique_patch_ids_csv(pred_path, patch_col="patch_id")
    available = [pid for pid in manifest_df["patch_id"].tolist() if pid in pred_patch_set]
    if not available:
        raise RuntimeError("No overlapping patch_id between manifest and pred_cells.csv")

    if args.patch_ids:
        requested = [p.strip() for p in str(args.patch_ids).split(",") if p.strip()]
        patch_ids = [p for p in requested if p in set(available)]
    else:
        rng = np.random.default_rng(seed)
        n = min(limit, len(available))
        idx = rng.choice(len(available), size=n, replace=False)
        patch_ids = [available[int(i)] for i in np.sort(idx)]

    selected_df = pd.DataFrame(
        [{"order": i + 1, "patch_id": pid, "seed": seed, "limit": limit} for i, pid in enumerate(patch_ids)],
        columns=["order", "patch_id", "seed", "limit"],
    )
    selected_df.to_csv(viz_root / "selected_patch_ids.csv", index=False)

    logger.info("visualize-3d start run_id=%s selected=%d", run_id, len(patch_ids))
    logger.info("load prediction subset rows for selected patches")
    pred_df = _load_pred_subset_chunked(pred_path, patch_ids=patch_ids, chunksize=read_chunksize)
    pred_by_patch = {pid: g.reset_index(drop=True) for pid, g in pred_df.groupby("patch_id")}
    logger.info("prediction subset loaded rows=%d patches=%d", len(pred_df), len(pred_by_patch))

    nuclei_by_patch = None
    if nuclei_path is not None:
        logger.info("load nuclei subset rows for selected patches")
        nuclei_df = _load_nuclei_subset_chunked(nuclei_path, patch_ids=patch_ids, chunksize=read_chunksize)
        nuclei_by_patch = {pid: g.reset_index(drop=True) for pid, g in nuclei_df.groupby("patch_id")}
        logger.info("nuclei subset loaded rows=%d patches=%d", len(nuclei_df), len(nuclei_by_patch))

    summary_rows: List[Dict] = []
    fail_rows: List[Dict] = []

    for i, patch_id in enumerate(patch_ids, start=1):
        patch_dir = viz_root / patch_id
        patch_dir.mkdir(parents=True, exist_ok=True)
        try:
            if patch_id not in manifest_map.index:
                raise KeyError(f"patch_id not in manifest: {patch_id}")
            image_path = Path(str(manifest_map.loc[patch_id, "image_path"]))
            if not image_path.exists():
                raise FileNotFoundError(f"image not found: {image_path}")
            image = np.array(Image.open(image_path).convert("RGB"))
            Image.fromarray(image).save(patch_dir / "raw.png")

            if nuclei_by_patch is not None:
                df_overlay = nuclei_by_patch.get(patch_id, pd.DataFrame(columns=REQUIRED_NUCLEI_COLS))
            else:
                # Fallback: use r_nuc/x/y from prediction table (already from segmentation output).
                df_pred_local = pred_by_patch.get(patch_id, pd.DataFrame(columns=REQUIRED_PRED_COLS))
                df_overlay = df_pred_local[["cell_id", "x", "y", "r_nuc"]].reset_index(drop=True)
            overlay = _make_nuclei_overlay_from_rows(
                image,
                df_overlay,
                swap_xy=overlay_swap_xy,
                flip_x=overlay_flip_x,
                flip_y=overlay_flip_y,
            )
            Image.fromarray(overlay).save(patch_dir / "nuclei_mask_points.png")

            df_patch = pred_by_patch.get(patch_id, pd.DataFrame(columns=REQUIRED_PRED_COLS))
            if df_patch.empty:
                raise RuntimeError(f"no predicted rows for patch_id={patch_id}")
            n_show, n_total = _render_scene3d_html(
                df_patch=df_patch,
                out_html=patch_dir / "scene3d.html",
                patch_id=patch_id,
                color_by=color_by,
                color_scale=color_scale,
                point_size=point_size,
                sphere_opacity=sphere_opacity,
                max_spheres=max_spheres,
                seed=seed,
                marker_size_mode=marker_size_mode,
                camera_projection=camera_projection,
                sphere_render_mode=sphere_render_mode,
                sphere_mesh_resolution=sphere_mesh_resolution,
            )
            _write_panel_html(patch_dir / "panel.html", patch_id=patch_id)

            row = {
                "patch_id": patch_id,
                "rel_dir": patch_id,
                "status": "ok",
                "n_cells": int(n_total),
                "n_cells_rendered": int(n_show),
                "mean_z": round(float(df_patch["z"].mean()), 6),
                "std_z": round(float(df_patch["z"].std(ddof=0)), 6),
                "mean_R_ratio": round(float(df_patch["R_ratio"].mean()), 6),
                "mean_overlap_local": round(float(_calc_patch_mean_overlap_local(df_patch, k=k)), 6),
                "mask_source": "existing_nuclei_disk",
            }
            summary_rows.append(row)
            logger.info(
                "patch %d/%d id=%s n_cells=%d rendered=%d",
                i,
                len(patch_ids),
                patch_id,
                n_total,
                n_show,
            )
        except Exception as e:
            logger.exception("visualize failed patch_id=%s", patch_id)
            fail_rows.append({"patch_id": patch_id, "error": str(e)})
            summary_rows.append({"patch_id": patch_id, "rel_dir": patch_id, "status": "failed"})

    pd.DataFrame(
        summary_rows,
        columns=[
            "patch_id",
            "rel_dir",
            "status",
            "n_cells",
            "n_cells_rendered",
            "mean_z",
            "std_z",
            "mean_R_ratio",
            "mean_overlap_local",
            "mask_source",
        ],
    ).to_csv(viz_root / "visualize_summary.csv", index=False)
    pd.DataFrame(fail_rows, columns=["patch_id", "error"]).to_csv(viz_root / "visualize_failures.csv", index=False)
    _write_index_html(viz_root / "index.html", rows=summary_rows, run_id=run_id)

    logger.info("visualize-3d done success=%d failed=%d", len(summary_rows) - len(fail_rows), len(fail_rows))
    print(f"[visualize-3d] run_id={run_id}")
    print(f"[visualize-3d] output={viz_root}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    output_root = Path(cfg["output_root"])
    run_id = args.run_id
    if not run_id:
        raise ValueError("--run-id is required for evaluate")
    dirs = ensure_run_dirs(output_root, run_id)

    metrics_path = dirs.predictions / "metrics.csv"
    pred_path = dirs.predictions / "pred_cells.csv"

    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics missing: {metrics_path}")
    if not pred_path.exists():
        raise FileNotFoundError(f"prediction missing: {pred_path}")

    metrics_df = pd.read_csv(metrics_path)
    pred_df = pd.read_csv(pred_path)

    # loss curve
    plt.figure(figsize=(8, 4))
    plt.plot(metrics_df["epoch"], metrics_df["loss_total"], label="loss_total")
    if "loss_contact" in metrics_df.columns:
        plt.plot(metrics_df["epoch"], metrics_df["loss_contact"], label="loss_contact")
    elif "loss_overlap" in metrics_df.columns:
        plt.plot(metrics_df["epoch"], metrics_df["loss_overlap"], label="loss_overlap")
    plt.plot(metrics_df["epoch"], metrics_df["loss_smooth"], label="loss_smooth")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(dirs.figures / "loss_curve.png", dpi=150)
    plt.close()

    # z histogram
    plt.figure(figsize=(6, 4))
    plt.hist(pred_df["z"].to_numpy(), bins=30)
    plt.xlabel("z")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(dirs.figures / "z_hist.png", dpi=150)
    plt.close()

    # R ratio histogram
    plt.figure(figsize=(6, 4))
    plt.hist(pred_df["R_ratio"].to_numpy(), bins=30)
    plt.xlabel("R / r_nuc")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(dirs.figures / "R_ratio_hist.png", dpi=150)
    plt.close()

    # overlap before-after
    k = _resolve_graph_k(cfg)
    overlap_before = _calc_mean_overlap(pred_df, k=k, use_pred=False, cfg=cfg)
    overlap_after = _calc_mean_overlap(pred_df, k=k, use_pred=True, cfg=cfg)

    plt.figure(figsize=(5, 4))
    plt.bar(["before", "after"], [overlap_before, overlap_after])
    plt.ylabel("mean overlap")
    plt.tight_layout()
    plt.savefig(dirs.figures / "overlap_before_after.png", dpi=150)
    plt.close()

    summary_path = dirs.predictions / "eval_summary.json"
    summary_path.write_text(
        json.dumps({"mean_overlap_before": overlap_before, "mean_overlap_after": overlap_after}, indent=2),
        encoding="utf-8",
    )

    print(f"[evaluate] run_id={run_id}")
    print(f"[evaluate] figures={dirs.figures}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Neural3DRecon reproducible MVP CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_patchify = sub.add_parser("patchify-brca1000", help="Sample 1000x1000 tissue-rich patches from large BRCA PNG slides")
    p_patchify.add_argument("--config", required=True)
    p_patchify.set_defaults(func=cmd_patchify_brca1000)

    p_patchify_svs = sub.add_parser(
        "patchify-brca1000-svs",
        help="Sample 1000x1000 tissue-rich patches from BRCA SVS slides (level 0)",
    )
    p_patchify_svs.add_argument("--config", required=True)
    p_patchify_svs.set_defaults(func=cmd_patchify_brca1000_svs)

    p_manifest = sub.add_parser("prepare-manifest", help="Build deterministic manifest from PNG patches")
    p_manifest.add_argument("--config", required=True)
    p_manifest.add_argument("--limit", type=int, default=100)
    p_manifest.set_defaults(func=cmd_prepare_manifest)

    p_seg = sub.add_parser("segment-nuclei", help="Run nuclei segmentation and feature extraction")
    p_seg.add_argument("--config", required=True)
    p_seg.add_argument("--run-id", default=None)
    p_seg.set_defaults(func=cmd_segment_nuclei)

    p_train = sub.add_parser("train", help="Train MLP/GraphSAGE with geometric constraints")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--run-id", default=None)
    p_train.add_argument("--nuclei-csv", default=None)
    p_train.add_argument("--manifest-csv", default=None)
    p_train.set_defaults(func=cmd_train)

    p_export = sub.add_parser("export-csv", help="Export per-cell pseudo 3D predictions")
    p_export.add_argument("--config", required=True)
    p_export.add_argument("--run-id", required=True)
    p_export.add_argument("--nuclei-csv", default=None)
    p_export.add_argument("--ckpt", default=None)
    p_export.set_defaults(func=cmd_export_csv)

    p_eval = sub.add_parser("evaluate", help="Generate required figures and summary metrics")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--run-id", required=True)
    p_eval.set_defaults(func=cmd_evaluate)

    p_viz = sub.add_parser("visualize-3d", help="Generate raw/cellpose/3D visualization panels")
    p_viz.add_argument("--config", required=True)
    p_viz.add_argument("--run-id", required=True)
    p_viz.add_argument("--nuclei-csv", default=None)
    p_viz.add_argument("--pred-csv", default=None)
    p_viz.add_argument("--manifest-csv", default=None)
    p_viz.add_argument("--limit", type=int, default=None)
    p_viz.add_argument("--patch-ids", default=None, help="Comma-separated patch ids")
    p_viz.set_defaults(func=cmd_visualize_3d)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
