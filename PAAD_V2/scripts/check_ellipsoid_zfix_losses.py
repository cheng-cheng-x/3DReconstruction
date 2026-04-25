from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ellipsoid_zfix.losses import _nucleus_surface_points, losses_for_patch, fibonacci_sphere  # noqa: E402


def _cfg() -> dict:
    return {
        "ellipsoid_zfix": {
            "beta": 1.0,
            "model": {"z_max": 60.0, "diag_eps": 1e-3, "q_eps": 1e-4},
            "contain3d": {"theta_samples": 72, "s_samples": 17, "rho_interp": "linear_periodic"},
            "ncr": {"eta_min": 0.20, "eta_max": 0.50},
            "pair": {"max_pairs": 1024, "test_dirs": 24},
            "loss": {
                "lambda_contain3d": 1.0,
                "lambda_ncr": 0.25,
                "lambda_pair": 1.0,
                "lambda_shift": 0.001,
                "tau_min": 0.2,
                "tau_max": 3.0,
                "pair_max_pairs": 1024,
                "pair_test_dirs": 24,
            },
        }
    }


def check_geometry() -> None:
    n, m = 1, 36
    r = 10.0
    xy = torch.tensor([[100.0, 120.0]], dtype=torch.float32)
    rho2d = torch.full((n, m), r, dtype=torch.float32)

    pts = _nucleus_surface_points(
        xy=xy,
        rho2d=rho2d,
        beta=1.0,
        theta_samples=72,
        s_samples=17,
        rho_interp="linear_periodic",
    )
    assert torch.isfinite(pts).all(), "geometry has NaN/Inf"
    pts = pts.view(n, 72, 17, 3)

    s0 = 17 // 2
    mid = pts[0, :, s0, :]
    center_xy = xy[0]
    radial_mid = torch.sqrt((mid[:, 0] - center_xy[0]) ** 2 + (mid[:, 1] - center_xy[1]) ** 2)
    assert torch.allclose(radial_mid.mean(), torch.tensor(r), atol=0.25), "s=0 slice does not recover 2D radius"

    top = pts[0, :, -1, :2]
    bot = pts[0, :, 0, :2]
    assert torch.max(torch.linalg.norm(top - center_xy, dim=1)) < 1e-3, "top pole does not close"
    assert torch.max(torch.linalg.norm(bot - center_xy, dim=1)) < 1e-3, "bottom pole does not close"


def check_loss_directions() -> None:
    cfg = _cfg()
    m = 36
    xy = torch.tensor([[100.0, 100.0]], dtype=torch.float32)
    rho2d = torch.full((1, m), 8.0, dtype=torch.float32)
    sample = {
        "xy": xy,
        "rho2d": rho2d,
        "edge_src": torch.zeros((0,), dtype=torch.long),
        "edge_dst": torch.zeros((0,), dtype=torch.long),
        "mask_area": torch.tensor([math.pi * 8.0 * 8.0], dtype=torch.float32),
    }
    vtest = fibonacci_sphere(24)

    out_small = {
        "dxdy": torch.zeros((1, 2), dtype=torch.float32),
        "z_raw": torch.zeros((1,), dtype=torch.float32),
        "diag_raw": torch.full((1, 3), 3.0, dtype=torch.float32),
        "off": torch.zeros((1, 3), dtype=torch.float32),
    }
    out_big = {
        "dxdy": torch.zeros((1, 2), dtype=torch.float32),
        "z_raw": torch.zeros((1,), dtype=torch.float32),
        "diag_raw": torch.full((1, 3), -4.0, dtype=torch.float32),
        "off": torch.zeros((1, 3), dtype=torch.float32),
    }
    out_mid = {
        "dxdy": torch.zeros((1, 2), dtype=torch.float32),
        "z_raw": torch.zeros((1,), dtype=torch.float32),
        "diag_raw": torch.full((1, 3), -0.5, dtype=torch.float32),
        "off": torch.zeros((1, 3), dtype=torch.float32),
    }

    l_small = losses_for_patch(sample=sample, out=out_small, cfg=cfg, vtest=vtest)
    l_big = losses_for_patch(sample=sample, out=out_big, cfg=cfg, vtest=vtest)
    l_mid = losses_for_patch(sample=sample, out=out_mid, cfg=cfg, vtest=vtest)

    assert float(l_small["l_contain3d"]) > float(l_big["l_contain3d"]), "contain3D direction failed"

    ncr_small = float(l_small["l_ncr"])
    ncr_big = float(l_big["l_ncr"])
    ncr_mid = float(l_mid["l_ncr"])
    assert ncr_small > ncr_mid, "NCR upper-side penalty not active"
    assert ncr_big > ncr_mid, "NCR lower-side penalty not active"


def main() -> None:
    check_geometry()
    check_loss_directions()
    print("[OK] ellipsoid_zfix analytic contain3d + ncr checks passed")


if __name__ == "__main__":
    main()
