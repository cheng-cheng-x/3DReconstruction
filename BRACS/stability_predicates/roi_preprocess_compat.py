"""Compatibility helpers copied (minimally) from roi_preprocess internals.

We keep these here to avoid importing training-time packages via relative imports
that may drift, while still reusing the exact model class and tensor merge logic.
"""

from __future__ import annotations

from typing import Any, Dict

import torch


def import_ellipsoid_mpnn():
    """Import EllipsoidMPNN from BRCA_V2/src (same logic as roi_preprocess/smoke_forward_tiles.py)."""
    import sys
    from pathlib import Path

    here = Path(__file__).resolve()
    proj_root = here.parents[3]  # .../Code/BRACS/stability_predicates/roi_preprocess_compat.py
    src = proj_root / "Code" / "BRCA_V2" / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from elc_iso_radius_grow.model import EllipsoidMPNN  # type: ignore

    return EllipsoidMPNN


def merge_one_sample(
    *,
    xy,
    rho2d,
    edge_src,
    edge_dst,
    edge_feat,
    mask_area,
    device: torch.device,
) -> Dict[str, Any]:
    x = torch.from_numpy(
        __import__("numpy").concatenate([xy.astype("float32"), rho2d.astype("float32")], axis=1)
    ).to(device)
    return {
        "x": x,
        "edge_src": torch.from_numpy(edge_src.astype("int64")).to(device),
        "edge_dst": torch.from_numpy(edge_dst.astype("int64")).to(device),
        "edge_feat": torch.from_numpy(edge_feat.astype("float32")).to(device),
        "mask_area": torch.from_numpy(mask_area.astype("float32")).to(device),
    }

