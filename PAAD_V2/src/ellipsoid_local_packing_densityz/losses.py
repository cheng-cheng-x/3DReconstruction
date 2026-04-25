from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F


TWO_PI = float(2.0 * math.pi)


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
    t = np.linspace(0.0, TWO_PI, num=int(max(8, m)), endpoint=False, dtype=np.float32)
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


def _compute_a2d_from_rho(rho2d: torch.Tensor) -> torch.Tensor:
    # Polar-area approximation from sampled radii: A = 1/2 * int rho(theta)^2 dtheta.
    m = max(1, int(rho2d.shape[1]))
    dtheta = float(TWO_PI / float(m))
    return 0.5 * dtheta * torch.sum(rho2d * rho2d, dim=1)


def _nucleus_surface_points(
    xy: torch.Tensor,
    z_center: torch.Tensor,
    rho2d: torch.Tensor,
    beta: float,
    theta_samples: int,
    s_samples: int,
    rho_interp: str,
) -> torch.Tensor:
    # Build equivalent 3D nucleus from an analytic closed surface:
    # u(theta,s)=(
    #   x + rho(theta)*sqrt(1-s^2)*cos(theta),
    #   y + rho(theta)*sqrt(1-s^2)*sin(theta),
    #   t_a*s
    # )
    # where t_a = beta * sqrt(mean(rho^2)).
    n, m = rho2d.shape
    device = xy.device
    dtype = xy.dtype

    theta_samples = int(max(8, theta_samples))
    s_samples = int(max(3, s_samples))
    if rho_interp != "linear_periodic":
        raise ValueError(f"unsupported contain3d.rho_interp={rho_interp}, expected linear_periodic")

    theta = torch.linspace(0.0, TWO_PI, steps=theta_samples + 1, device=device, dtype=dtype)[:-1]  # [T]
    # periodic linear interpolation from rho2d sampled on uniform M angles
    theta_idx = theta * (float(m) / TWO_PI)
    idx0 = torch.floor(theta_idx).to(dtype=torch.long) % m
    idx1 = (idx0 + 1) % m
    w = (theta_idx - torch.floor(theta_idx)).to(dtype=dtype)  # [T]

    rho0 = rho2d[:, idx0]  # [N,T]
    rho1 = rho2d[:, idx1]  # [N,T]
    rho_theta = (1.0 - w.unsqueeze(0)) * rho0 + w.unsqueeze(0) * rho1  # [N,T]
    t_a = float(beta) * torch.sqrt(torch.clamp(torch.mean(rho2d * rho2d, dim=1), min=1e-6))  # [N]

    s = torch.linspace(-1.0, 1.0, steps=s_samples, device=device, dtype=dtype)  # [S]
    xy_scale = torch.sqrt(torch.clamp(1.0 - s * s, min=0.0))  # [S]
    cos_t = torch.cos(theta)  # [T]
    sin_t = torch.sin(theta)  # [T]

    # Nuclear center is (x_obs, y_obs, z_nuc).
    x_obs = xy[:, 0].unsqueeze(1).unsqueeze(2)  # [N,1,1]
    y_obs = xy[:, 1].unsqueeze(1).unsqueeze(2)  # [N,1,1]
    z_obs = z_center.view(-1, 1, 1)  # [N,1,1]
    rho_3d = rho_theta.unsqueeze(2) * xy_scale.view(1, 1, -1)  # [N,T,S]

    x = x_obs + rho_3d * cos_t.view(1, -1, 1)
    y = y_obs + rho_3d * sin_t.view(1, -1, 1)
    z = z_obs + t_a.view(-1, 1, 1) * s.view(1, 1, -1)
    z = z.expand(n, theta_samples, s_samples)

    pts = torch.stack([x, y, z], dim=-1).reshape(n, theta_samples * s_samples, 3)
    return pts


def _ellipsoid_volume_from_q(q: torch.Tensor) -> torch.Tensor:
    # For (x-c)^T Q (x-c)<=1, semi-axes are 1/sqrt(lambda_i(Q)).
    evals = torch.linalg.eigvalsh(q)
    evals = torch.clamp(evals, min=1e-9)
    axes = torch.rsqrt(evals)
    return (4.0 / 3.0) * math.pi * axes[:, 0] * axes[:, 1] * axes[:, 2]


def _axis_support_from_q(q: torch.Tensor, q_min: float, eps: float) -> torch.Tensor:
    # Axis-support prior: q_a = r_min / (r1 + r2 + r3), where r_i are ellipsoid semi-axes.
    evals = torch.linalg.eigvalsh(q)
    evals = torch.clamp(evals, min=max(float(eps), 1e-9))
    axes = torch.rsqrt(evals)
    r_min = axes.min(dim=1).values
    q_ratio = r_min / torch.clamp(axes.sum(dim=1), min=max(float(eps), 1e-6))
    return F.relu(q_ratio.new_tensor(float(q_min)) - q_ratio).pow(2)


def get_z_upper_bound(zcfg: Dict[str, Any]) -> float:
    zrange = zcfg.get("z_range", {})
    mode = str(zrange.get("mode", "dynamic_from_um")).lower()
    if mode == "dynamic_from_um":
        slice_thickness_um = float(zcfg.get("slice_thickness_um", 45.0))
        um_per_pixel = float(zcfg.get("um_per_pixel", 0.25))
        if um_per_pixel <= 0.0:
            raise ValueError(f"um_per_pixel must be > 0, got {um_per_pixel}")
        return float(slice_thickness_um / um_per_pixel)
    return float(zcfg.get("model", {}).get("z_max", 180.0))


def _density2d_knn_area(
    xy: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    k_default: int,
    eps: float,
) -> torch.Tensor:
    # Approximate local 2D density by neighbor count / pi * (mean_neighbor_distance)^2.
    n = int(xy.shape[0])
    if n <= 0:
        return torch.zeros((0,), dtype=xy.dtype, device=xy.device)
    if edge_src.numel() == 0:
        return torch.full((n,), float(max(1, k_default)), dtype=xy.dtype, device=xy.device)

    d = torch.sqrt(torch.clamp((xy[edge_dst] - xy[edge_src]).pow(2).sum(dim=1), min=float(eps)))
    sum_d = torch.zeros((n,), dtype=xy.dtype, device=xy.device)
    cnt = torch.zeros((n,), dtype=xy.dtype, device=xy.device)
    sum_d.index_add_(0, edge_src, d)
    cnt.index_add_(0, edge_src, torch.ones_like(d, dtype=xy.dtype))
    mean_d = sum_d / torch.clamp(cnt, min=1.0)
    area = math.pi * torch.clamp(mean_d, min=float(eps)).pow(2)
    return cnt / torch.clamp(area, min=float(eps))


def _densityz_band_penalty_from_q(
    q: torch.Tensor,
    density2d: torch.Tensor,
    cfg: Dict[str, Any],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dcfg = cfg.get("densityz", {})
    alpha = float(dcfg.get("map_alpha", 0.8))
    beta = float(dcfg.get("map_beta", 0.0))
    occ_min = float(dcfg.get("occ_min", 0.25))
    occ_max = float(dcfg.get("occ_max", 2.0))
    band_low_ratio = float(dcfg.get("band_low_ratio", 0.70))
    band_high_ratio = float(dcfg.get("band_high_ratio", 1.30))

    evals = torch.linalg.eigvalsh(q)
    evals = torch.clamp(evals, min=max(float(eps), 1e-9))
    axes = torch.rsqrt(evals)
    h_pred = 2.0 * axes.min(dim=1).values

    # Dense neighborhood -> smaller occupiable thickness.
    h_occ = occ_min + (occ_max - occ_min) * torch.exp(-alpha * torch.clamp(density2d, min=0.0))
    h_occ = torch.clamp(h_occ + beta, min=occ_min, max=occ_max)
    h_low = h_occ * band_low_ratio
    h_high = h_occ * band_high_ratio
    pen = F.relu(h_pred - h_high).pow(2) + F.relu(h_low - h_pred).pow(2)
    return pen, h_occ, h_pred


def losses_for_patch(
    sample: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
    vtest: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    eps = 1e-6
    xy = sample["xy"]
    rho2d = sample["rho2d"]
    edge_src = sample["edge_src"]
    edge_dst = sample["edge_dst"]

    n, m = rho2d.shape
    if n == 0:
        z = torch.zeros((0,), dtype=xy.dtype, device=xy.device)
        zero = z.sum()
        return {
            "loss": zero,
            "l_contain3d": zero,
            "l_ncr": zero,
            "l_axis": zero,
            "l_sep": zero,
            "l_contact_soft": zero,
            "l_shift": zero,
            "l_zrange": zero,
            "l_zspread": zero,
            "l_densityz": zero,
        }

    zcfg = cfg["ellipsoid_local_packing_densityz"]
    lcfg = zcfg["loss"]
    z_max = get_z_upper_bound(zcfg)
    shift = out["dxdy"]
    z_cell = z_max * torch.sigmoid(out["z_cell_raw"])
    z_nuc = out["z_nuc_raw"]
    L = build_L(out["diag_raw"], out["off"], eps=float(zcfg["model"].get("diag_eps", 1e-3)))
    Q = build_Q(L, eps=float(zcfg["model"].get("q_eps", 1e-4)))

    # contain3D
    beta = float(zcfg.get("beta", 1.0))
    contain_cfg = zcfg.get("contain3d", {})
    pts = _nucleus_surface_points(
        xy=xy,
        z_center=z_nuc,
        rho2d=rho2d,
        beta=beta,
        theta_samples=int(contain_cfg.get("theta_samples", 72)),
        s_samples=int(contain_cfg.get("s_samples", 17)),
        rho_interp=str(contain_cfg.get("rho_interp", "linear_periodic")),
    )
    cxy = xy + shift
    c = torch.cat([cxy, z_cell.unsqueeze(1)], dim=1)
    w = pts - c.unsqueeze(1)
    phi = torch.einsum("nki,nij,nkj->nk", w, Q, w)
    l_contain3d = F.relu(phi - 1.0).pow(2).mean()

    # NCR
    a2d = _compute_a2d_from_rho(rho2d=rho2d)
    t_a = beta * torch.sqrt(torch.clamp(torch.mean(rho2d * rho2d, dim=1), min=eps))
    v_nuc = (4.0 / 3.0) * t_a * a2d
    v_cell = _ellipsoid_volume_from_q(Q)
    eta = v_nuc / torch.clamp(v_cell, min=eps)
    eta_min = float(zcfg.get("ncr", {}).get("eta_min", 0.20))
    eta_max = float(zcfg.get("ncr", {}).get("eta_max", 0.50))
    l_ncr = (F.relu(eta_min - eta).pow(2) + F.relu(eta - eta_max).pow(2)).mean()
    q_min = float(zcfg.get("axis_support", {}).get("q_min", 0.12))
    l_axis = _axis_support_from_q(Q, q_min=q_min, eps=eps).mean()

    z_min = float(zcfg.get("z_range", {}).get("z_min", 0.0))
    l_zrange = (F.relu(z_min - z_nuc).pow(2) + F.relu(z_nuc - z_max).pow(2)).mean()
    zspread_cfg = zcfg.get("z_spread", {})
    v_min = float(zspread_cfg.get("v_min", 0.01))
    min_cells_for_spread = int(zspread_cfg.get("min_cells_for_spread", 8))
    if int(n) < min_cells_for_spread:
        l_zspread = torch.zeros((), dtype=xy.dtype, device=xy.device)
    else:
        var_z = torch.mean((z_nuc - torch.mean(z_nuc)).pow(2))
        l_zspread = F.relu(var_z.new_tensor(v_min) - var_z).pow(2)

    dcfg = zcfg.get("densityz", {})
    k_den = int(dcfg.get("k", zcfg.get("graph_k", 8)))
    density2d = _density2d_knn_area(xy=xy, edge_src=edge_src, edge_dst=edge_dst, k_default=k_den, eps=eps)
    density_pen, _h_occ, _h_pred = _densityz_band_penalty_from_q(Q, density2d=density2d, cfg=zcfg, eps=eps)
    l_densityz = density_pen.mean()

    # local packing: separation + light contact band
    pairs = unique_pairs(edge_src=edge_src, edge_dst=edge_dst)
    if pairs.numel() == 0:
        l_sep = torch.zeros((), dtype=xy.dtype, device=xy.device)
        l_contact_soft = torch.zeros((), dtype=xy.dtype, device=xy.device)
    else:
        pcfg = zcfg.get("packing", {})
        max_pairs = int(pcfg.get("max_pairs", lcfg.get("pair_max_pairs", 1024)))
        if pairs.shape[0] > max_pairs:
            pidx = torch.randperm(pairs.shape[0], device=pairs.device)[:max_pairs]
            pairs = pairs[pidx]

        i = pairs[:, 0]
        j = pairs[:, 1]
        ci = c[i]
        cj = c[j]

        Qi_inv = torch.linalg.inv(Q[i])
        Qj_inv = torch.linalg.inv(Q[j])

        v = vtest.to(device=xy.device, dtype=xy.dtype)
        vi = v.unsqueeze(0).expand(i.shape[0], -1, -1)

        si = torch.sqrt(torch.clamp(torch.einsum("pvi,pij,pvj->pv", vi, Qi_inv, vi), min=eps))
        sj = torch.sqrt(torch.clamp(torch.einsum("pvi,pij,pvj->pv", vi, Qj_inv, vi), min=eps))
        pi = torch.einsum("pi,vi->pv", ci, v)
        pj = torch.einsum("pi,vi->pv", cj, v)

        hi, li = pi + si, pi - si
        hj, lj = pj + sj, pj - sj
        sep = torch.maximum(lj - hi, li - hj)
        smax = sep.max(dim=1).values

        margin_sep = float(pcfg.get("margin_sep", 0.2))
        contact_low = float(pcfg.get("contact_band_low", 0.2))
        contact_high = float(pcfg.get("contact_band_high", 1.6))
        l_sep = F.relu(margin_sep - smax).pow(2).mean()
        l_contact_soft = F.relu(smax - contact_high).pow(2).mean()
        if bool(pcfg.get("contact_below_penalty", False)):
            l_contact_soft = l_contact_soft + F.relu(contact_low - smax).pow(2).mean()

    # shift
    l_shift = shift.pow(2).sum(dim=1).mean()

    loss = (
        float(lcfg.get("lambda_contain3d", 1.0)) * l_contain3d
        + float(lcfg.get("lambda_ncr", 0.2)) * l_ncr
        + float(lcfg.get("lambda_axis", 0.2)) * l_axis
        + float(lcfg.get("lambda_sep", 1.0)) * l_sep
        + float(lcfg.get("lambda_contact", 0.2)) * l_contact_soft
        + float(lcfg.get("lambda_shift", 0.001)) * l_shift
        + float(lcfg.get("lambda_zrange", 0.02)) * l_zrange
        + float(lcfg.get("lambda_zspread", 0.05)) * l_zspread
        + float(lcfg.get("lambda_densityz", 0.10)) * l_densityz
    )
    return {
        "loss": loss,
        "l_contain3d": l_contain3d,
        "l_ncr": l_ncr,
        "l_axis": l_axis,
        "l_sep": l_sep,
        "l_contact_soft": l_contact_soft,
        "l_shift": l_shift,
        "l_zrange": l_zrange,
        "l_zspread": l_zspread,
        "l_densityz": l_densityz,
    }


def _segment_mean(values: torch.Tensor, batch_idx: torch.Tensor, n_batch: int) -> torch.Tensor:
    if values.numel() == 0:
        return torch.zeros((n_batch,), dtype=values.dtype, device=values.device)
    out_sum = torch.zeros((n_batch,), dtype=values.dtype, device=values.device)
    out_cnt = torch.zeros((n_batch,), dtype=values.dtype, device=values.device)
    out_sum.index_add_(0, batch_idx, values)
    out_cnt.index_add_(0, batch_idx, torch.ones_like(values))
    return out_sum / torch.clamp(out_cnt, min=1.0)


def _segment_count(batch_idx: torch.Tensor, n_batch: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    out_cnt = torch.zeros((n_batch,), dtype=dtype, device=device)
    if batch_idx.numel() == 0:
        return out_cnt
    out_cnt.index_add_(0, batch_idx, torch.ones_like(batch_idx, dtype=dtype))
    return out_cnt


def losses_for_merged(
    sample: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
    vtest: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    eps = 1e-6
    xy = sample["xy"]
    rho2d = sample["rho2d"]
    edge_src = sample["edge_src"]
    edge_dst = sample["edge_dst"]
    node_batch = sample["node_batch"]
    n_batch = int(sample["n_batch"])

    n = int(rho2d.shape[0])
    if n == 0:
        zero = xy.sum() * 0.0
        return {
            "loss": zero,
            "l_contain3d": zero,
            "l_ncr": zero,
            "l_axis": zero,
            "l_sep": zero,
            "l_contact_soft": zero,
            "l_shift": zero,
            "l_zrange": zero,
            "l_zspread": zero,
            "l_densityz": zero,
        }

    zcfg = cfg["ellipsoid_local_packing_densityz"]
    lcfg = zcfg["loss"]
    z_max = get_z_upper_bound(zcfg)
    shift = out["dxdy"]
    z_cell = z_max * torch.sigmoid(out["z_cell_raw"])
    z_nuc = out["z_nuc_raw"]
    L = build_L(out["diag_raw"], out["off"], eps=float(zcfg["model"].get("diag_eps", 1e-3)))
    Q = build_Q(L, eps=float(zcfg["model"].get("q_eps", 1e-4)))

    # contain3D (patch-equal averaging)
    beta = float(zcfg.get("beta", 1.0))
    contain_cfg = zcfg.get("contain3d", {})
    pts = _nucleus_surface_points(
        xy=xy,
        z_center=z_nuc,
        rho2d=rho2d,
        beta=beta,
        theta_samples=int(contain_cfg.get("theta_samples", 72)),
        s_samples=int(contain_cfg.get("s_samples", 17)),
        rho_interp=str(contain_cfg.get("rho_interp", "linear_periodic")),
    )
    cxy = xy + shift
    c = torch.cat([cxy, z_cell.unsqueeze(1)], dim=1)
    w = pts - c.unsqueeze(1)
    phi = torch.einsum("nki,nij,nkj->nk", w, Q, w)
    contain_per_node = F.relu(phi - 1.0).pow(2).mean(dim=1)
    contain_per_patch = _segment_mean(contain_per_node, node_batch, n_batch)
    l_contain3d = contain_per_patch.mean()

    # NCR (patch-equal averaging)
    a2d = _compute_a2d_from_rho(rho2d=rho2d)
    t_a = beta * torch.sqrt(torch.clamp(torch.mean(rho2d * rho2d, dim=1), min=eps))
    v_nuc = (4.0 / 3.0) * t_a * a2d
    v_cell = _ellipsoid_volume_from_q(Q)
    eta = v_nuc / torch.clamp(v_cell, min=eps)
    eta_min = float(zcfg.get("ncr", {}).get("eta_min", 0.20))
    eta_max = float(zcfg.get("ncr", {}).get("eta_max", 0.50))
    ncr_per_node = F.relu(eta_min - eta).pow(2) + F.relu(eta - eta_max).pow(2)
    ncr_per_patch = _segment_mean(ncr_per_node, node_batch, n_batch)
    l_ncr = ncr_per_patch.mean()
    q_min = float(zcfg.get("axis_support", {}).get("q_min", 0.12))
    axis_per_node = _axis_support_from_q(Q, q_min=q_min, eps=eps)
    axis_per_patch = _segment_mean(axis_per_node, node_batch, n_batch)
    l_axis = axis_per_patch.mean()

    z_min = float(zcfg.get("z_range", {}).get("z_min", 0.0))
    zrange_per_node = F.relu(z_min - z_nuc).pow(2) + F.relu(z_nuc - z_max).pow(2)
    zrange_per_patch = _segment_mean(zrange_per_node, node_batch, n_batch)
    l_zrange = zrange_per_patch.mean()
    zspread_cfg = zcfg.get("z_spread", {})
    v_min = float(zspread_cfg.get("v_min", 0.01))
    min_cells_for_spread = int(zspread_cfg.get("min_cells_for_spread", 8))
    zmean_per_patch = _segment_mean(z_nuc, node_batch, n_batch)
    zcentered2 = (z_nuc - zmean_per_patch[node_batch]).pow(2)
    zvar_per_patch = _segment_mean(zcentered2, node_batch, n_batch)
    counts_per_patch = _segment_count(node_batch, n_batch, dtype=xy.dtype, device=xy.device)
    active_mask = (counts_per_patch >= float(min_cells_for_spread)).to(dtype=xy.dtype)
    zspread_per_patch = F.relu(zvar_per_patch.new_tensor(v_min) - zvar_per_patch).pow(2) * active_mask
    l_zspread = zspread_per_patch.mean()

    dcfg = zcfg.get("densityz", {})
    k_den = int(dcfg.get("k", zcfg.get("graph_k", 8)))
    density2d = _density2d_knn_area(xy=xy, edge_src=edge_src, edge_dst=edge_dst, k_default=k_den, eps=eps)
    density_pen, _h_occ, _h_pred = _densityz_band_penalty_from_q(Q, density2d=density2d, cfg=zcfg, eps=eps)
    density_per_patch = _segment_mean(density_pen, node_batch, n_batch)
    l_densityz = density_per_patch.mean()

    # local packing (patch-equal averaging)
    pairs = unique_pairs(edge_src=edge_src, edge_dst=edge_dst)
    if pairs.numel() == 0:
        l_sep = torch.zeros((), dtype=xy.dtype, device=xy.device)
        l_contact_soft = torch.zeros((), dtype=xy.dtype, device=xy.device)
    else:
        pcfg = zcfg.get("packing", {})
        max_pairs = int(pcfg.get("max_pairs", lcfg.get("pair_max_pairs", 1024)))
        if max_pairs > 0 and pairs.shape[0] > max_pairs:
            pidx = torch.randperm(pairs.shape[0], device=pairs.device)[:max_pairs]
            pairs = pairs[pidx]

        i = pairs[:, 0]
        j = pairs[:, 1]
        pair_batch = node_batch[i]
        ci = c[i]
        cj = c[j]

        Qi_inv = torch.linalg.inv(Q[i])
        Qj_inv = torch.linalg.inv(Q[j])

        v = vtest.to(device=xy.device, dtype=xy.dtype)
        vi = v.unsqueeze(0).expand(i.shape[0], -1, -1)

        si = torch.sqrt(torch.clamp(torch.einsum("pvi,pij,pvj->pv", vi, Qi_inv, vi), min=eps))
        sj = torch.sqrt(torch.clamp(torch.einsum("pvi,pij,pvj->pv", vi, Qj_inv, vi), min=eps))
        pi = torch.einsum("pi,vi->pv", ci, v)
        pj = torch.einsum("pi,vi->pv", cj, v)

        hi, li = pi + si, pi - si
        hj, lj = pj + sj, pj - sj
        sep = torch.maximum(lj - hi, li - hj)
        smax = sep.max(dim=1).values

        margin_sep = float(pcfg.get("margin_sep", 0.2))
        contact_low = float(pcfg.get("contact_band_low", 0.2))
        contact_high = float(pcfg.get("contact_band_high", 1.6))
        sep_pen = F.relu(margin_sep - smax).pow(2)
        contact_pen = F.relu(smax - contact_high).pow(2)
        if bool(pcfg.get("contact_below_penalty", False)):
            contact_pen = contact_pen + F.relu(contact_low - smax).pow(2)
        sep_per_patch = _segment_mean(sep_pen, pair_batch, n_batch)
        contact_per_patch = _segment_mean(contact_pen, pair_batch, n_batch)
        l_sep = sep_per_patch.mean()
        l_contact_soft = contact_per_patch.mean()

    # shift (patch-equal averaging)
    shift_per_node = shift.pow(2).sum(dim=1)
    shift_per_patch = _segment_mean(shift_per_node, node_batch, n_batch)
    l_shift = shift_per_patch.mean()

    loss = (
        float(lcfg.get("lambda_contain3d", 1.0)) * l_contain3d
        + float(lcfg.get("lambda_ncr", 0.2)) * l_ncr
        + float(lcfg.get("lambda_axis", 0.2)) * l_axis
        + float(lcfg.get("lambda_sep", 1.0)) * l_sep
        + float(lcfg.get("lambda_contact", 0.2)) * l_contact_soft
        + float(lcfg.get("lambda_shift", 0.001)) * l_shift
        + float(lcfg.get("lambda_zrange", 0.02)) * l_zrange
        + float(lcfg.get("lambda_zspread", 0.05)) * l_zspread
        + float(lcfg.get("lambda_densityz", 0.10)) * l_densityz
    )
    return {
        "loss": loss,
        "l_contain3d": l_contain3d,
        "l_ncr": l_ncr,
        "l_axis": l_axis,
        "l_sep": l_sep,
        "l_contact_soft": l_contact_soft,
        "l_shift": l_shift,
        "l_zrange": l_zrange,
        "l_zspread": l_zspread,
        "l_densityz": l_densityz,
    }
