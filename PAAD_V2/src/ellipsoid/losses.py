from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def fibonacci_sphere(k: int) -> torch.Tensor:
    k = int(max(4, k))
    i = np.arange(k, dtype=np.float64)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    z = 1.0 - 2.0 * (i + 0.5) / float(k)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    theta = 2.0 * math.pi * i / phi
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return torch.tensor(np.stack([x, y, z], axis=1).astype(np.float32))


def angles_2d(m: int) -> torch.Tensor:
    t = np.linspace(0.0, 2.0 * math.pi, num=int(max(8, m)), endpoint=False, dtype=np.float32)
    return torch.tensor(t)


def build_L(diag_raw: torch.Tensor, off: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    n = diag_raw.shape[0]
    d = F.softplus(diag_raw) + float(eps)
    L = torch.zeros((n, 3, 3), dtype=diag_raw.dtype, device=diag_raw.device)
    L[:, 0, 0] = d[:, 0]
    L[:, 1, 1] = d[:, 1]
    L[:, 2, 2] = d[:, 2]
    L[:, 1, 0] = off[:, 0]
    L[:, 2, 0] = off[:, 1]
    L[:, 2, 1] = off[:, 2]
    return L


def build_Q(L: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    q = torch.bmm(L, L.transpose(1, 2))
    eye = torch.eye(3, dtype=L.dtype, device=L.device).unsqueeze(0)
    return q + float(eps) * eye


def unique_pairs(edge_src: torch.Tensor, edge_dst: torch.Tensor) -> torch.Tensor:
    if edge_src.numel() == 0:
        return torch.zeros((0, 2), dtype=torch.long, device=edge_src.device)
    a = torch.minimum(edge_src, edge_dst)
    b = torch.maximum(edge_src, edge_dst)
    p = torch.unique(torch.stack([a, b], dim=1), dim=0)
    return p[p[:, 0] != p[:, 1]]


def losses_for_patch(sample: Dict[str, torch.Tensor], out: Dict[str, torch.Tensor], cfg: Dict[str, Any], vtest: torch.Tensor) -> Dict[str, torch.Tensor]:
    eps = 1e-6
    xy = sample["xy"]
    rho2d = sample["rho2d"]
    edge_src = sample["edge_src"]
    edge_dst = sample["edge_dst"]

    n, m = rho2d.shape
    if n == 0:
        z = torch.zeros((0,), dtype=xy.dtype, device=xy.device)
        zero = z.sum()
        return {"loss": zero, "l_contain": zero, "l_margin": zero, "l_pair": zero, "l_smooth": zero, "l_shift": zero}

    ecfg = cfg["ellipsoid"]
    lcfg = ecfg["loss"]
    z_max = float(ecfg["model"].get("z_max", 60.0))
    shift = out["dxdy"]
    z = z_max * torch.sigmoid(out["z_raw"])
    L = build_L(out["diag_raw"], out["off"], eps=float(ecfg["model"].get("diag_eps", 1e-3)))
    Q = build_Q(L, eps=float(ecfg["model"].get("q_eps", 1e-4)))

    ang = angles_2d(m).to(xy.device)
    e = torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)  # [M,2]

    qxy = xy.unsqueeze(1) + rho2d.unsqueeze(2) * e.unsqueeze(0)  # [N,M,2]
    cxy = xy + shift
    w = torch.zeros((n, m, 3), dtype=xy.dtype, device=xy.device)
    w[:, :, :2] = qxy - cxy.unsqueeze(1)
    w[:, :, 2] = -z.unsqueeze(1)

    phi = torch.einsum("nmi,nij,nmj->nm", w, Q, w)
    l_contain = F.relu(phi - 1.0).pow(2).mean()

    gamma = 1.0 - phi
    tau_in = float(lcfg["tau_in"])
    tau_out = float(lcfg["tau_out"])
    l_margin = (F.relu(tau_in - gamma).pow(2) + float(lcfg.get("lambda_loose", 1.0)) * F.relu(gamma - tau_out).pow(2)).mean()

    pairs = unique_pairs(edge_src=edge_src, edge_dst=edge_dst)
    if pairs.numel() == 0:
        l_pair = torch.zeros((), dtype=xy.dtype, device=xy.device)
    else:
        max_pairs = int(lcfg.get("pair_max_pairs", 1024))
        if pairs.shape[0] > max_pairs:
            pidx = torch.randperm(pairs.shape[0], device=pairs.device)[:max_pairs]
            pairs = pairs[pidx]
        i = pairs[:, 0]
        j = pairs[:, 1]

        c3 = torch.cat([cxy, z.unsqueeze(1)], dim=1)
        Qi_inv = torch.linalg.inv(Q[i])
        Qj_inv = torch.linalg.inv(Q[j])
        v = vtest.to(xy.device)
        vi = v.unsqueeze(0).expand(i.shape[0], -1, -1)

        si = torch.sqrt(torch.clamp(torch.einsum("pvi,pij,pvj->pv", vi, Qi_inv, vi), min=eps))
        sj = torch.sqrt(torch.clamp(torch.einsum("pvi,pij,pvj->pv", vi, Qj_inv, vi), min=eps))
        ci = torch.einsum("pi,vi->pv", c3[i], v)
        cj = torch.einsum("pi,vi->pv", c3[j], v)
        hi, li = ci + si, ci - si
        hj, lj = cj + sj, cj - sj
        s1 = lj - hi
        s2 = li - hj
        sv = torch.maximum(s1, s2)
        S = sv.max(dim=1).values
        tau_min = float(lcfg["tau_min"])
        tau_max = float(lcfg["tau_max"])
        l_pair = (F.relu(tau_min - S).pow(2) + float(lcfg.get("lambda_far", 1.0)) * F.relu(S - tau_max).pow(2)).mean()

    pairs2 = unique_pairs(edge_src=edge_src, edge_dst=edge_dst)
    if pairs2.numel() == 0:
        l_smooth = torch.zeros((), dtype=xy.dtype, device=xy.device)
    else:
        i2 = pairs2[:, 0]
        j2 = pairs2[:, 1]
        pvec = torch.cat([out["diag_raw"], out["off"]], dim=1)
        l_smooth = (pvec[i2] - pvec[j2]).pow(2).mean()

    l_shift = shift.pow(2).sum(dim=1).mean()

    loss = (
        float(lcfg["lambda_contain"]) * l_contain
        + float(lcfg["lambda_margin"]) * l_margin
        + float(lcfg["lambda_pair"]) * l_pair
        + float(lcfg["lambda_smooth"]) * l_smooth
        + float(lcfg["lambda_shift"]) * l_shift
    )
    return {
        "loss": loss,
        "l_contain": l_contain,
        "l_margin": l_margin,
        "l_pair": l_pair,
        "l_smooth": l_smooth,
        "l_shift": l_shift,
    }
