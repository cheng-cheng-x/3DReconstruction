from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

TWO_PI = float(2.0 * math.pi)
_FIBONACCI_DIR_CACHE: Dict[tuple[int, str, str], torch.Tensor] = {}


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


def fibonacci_sphere_cached(k: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    k = int(max(4, k))
    key = (k, str(device), str(dtype))
    cached = _FIBONACCI_DIR_CACHE.get(key)
    if cached is None:
        cached = fibonacci_sphere(k).to(device=device, dtype=dtype)
        _FIBONACCI_DIR_CACHE[key] = cached
    return cached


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
    m = max(1, int(rho2d.shape[1]))
    dtheta = float(TWO_PI / float(m))
    return 0.5 * dtheta * torch.sum(rho2d * rho2d, dim=1)


def _rho_at_theta_linear_periodic(rho2d: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """rho2d: [N, M], theta: [T] -> [N, T]"""
    n, m = rho2d.shape
    device = rho2d.device
    dtype = rho2d.dtype
    theta_idx = theta * (float(m) / TWO_PI)
    idx0 = torch.floor(theta_idx).to(dtype=torch.long) % m
    idx1 = (idx0 + 1) % m
    w = (theta_idx - torch.floor(theta_idx)).to(dtype=dtype)
    rho0 = rho2d[:, idx0]
    rho1 = rho2d[:, idx1]
    return (1.0 - w.unsqueeze(0)) * rho0 + w.unsqueeze(0) * rho1


def _nucleus_surface_points_fibonacci(
    xy: torch.Tensor,
    z_nuc: torch.Tensor,
    rho2d: torch.Tensor,
    n_surf: int,
) -> torch.Tensor:
    """Equal-area Fibonacci directions on analytic nucleus; z thickness uses mean(rho)."""
    n, m = rho2d.shape
    device = xy.device
    dtype = xy.dtype
    n_surf = int(max(8, n_surf))
    dirs = fibonacci_sphere_cached(n_surf, device=device, dtype=dtype)
    s_m = dirs[:, 2]
    theta_m = torch.atan2(dirs[:, 1], dirs[:, 0]) + TWO_PI
    theta_m = torch.remainder(theta_m, TWO_PI)
    rho_theta = _rho_at_theta_linear_periodic(rho2d, theta_m)
    mean_rho = torch.mean(rho2d, dim=1).clamp(min=1e-6)
    xy_scale = torch.sqrt(torch.clamp(1.0 - s_m * s_m, min=0.0))
    cos_t = torch.cos(theta_m)
    sin_t = torch.sin(theta_m)
    x_obs = xy[:, 0].unsqueeze(1)
    y_obs = xy[:, 1].unsqueeze(1)
    z0 = z_nuc.view(-1, 1)
    x = x_obs + rho_theta * xy_scale.view(1, -1) * cos_t.view(1, -1)
    y = y_obs + rho_theta * xy_scale.view(1, -1) * sin_t.view(1, -1)
    z = z0 + mean_rho.view(-1, 1) * s_m.view(1, -1)
    return torch.stack([x, y, z], dim=-1)


def _ellipsoid_surface_points(c: torch.Tensor, Q: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """b_i(omega) = c_i + omega / sqrt(omega^T Q_i omega). c: [N,3], Q: [N,3,3], dirs: [M,3] -> [N,M,3]"""
    # quad[n,m] = dirs[m]^T Q[n] dirs[m]
    quad = torch.einsum("mi,nij,mj->nm", dirs, Q, dirs).clamp(min=1e-12)
    r = torch.rsqrt(quad)
    return c.unsqueeze(1) + r.unsqueeze(-1) * dirs.unsqueeze(0)


def _pairwise_min_surface_dist(B_i: torch.Tensor, B_j: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """B_i, B_j: [P, M, 3] -> d_star [P].  Chunked to avoid O(P*M^2) memory blow-up."""
    P = int(B_i.shape[0])
    if P == 0:
        return torch.zeros((0,), dtype=B_i.dtype, device=B_i.device)
    M = int(B_i.shape[1])
    # Keep cdist workspace in a moderate memory budget to increase arithmetic intensity.
    # bytes ~= chunk * M * M * sizeof(float)
    budget_bytes = 128 * 1024 * 1024
    elem_bytes = 4 if B_i.dtype in (torch.float16, torch.float32) else 8
    chunk = max(1, min(P, budget_bytes // max(M * M * elem_bytes, 1)))
    results = []
    for s in range(0, P, chunk):
        e = min(s + chunk, P)
        d = torch.cdist(B_i[s:e], B_j[s:e])
        results.append(d.reshape(e - s, -1).min(dim=1).values)
    return torch.cat(results, dim=0)


def _compute_delta_per_node(
    pairs: torch.Tensor,
    pair_d: torch.Tensor,
    n_nodes: int,
    kappa: float,
    tau: float,
    delta_min: float,
    delta_max: float,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Delta_i = clip(kappa * softmin_j d_ij*, ...). Fully vectorized via scatter_add."""
    if pairs.numel() == 0 or n_nodes <= 0:
        return torch.full((max(n_nodes, 0),), float(delta_max), dtype=dtype, device=device)
    src = torch.cat([pairs[:, 0], pairs[:, 1]], dim=0)
    d_vals = torch.cat([pair_d, pair_d], dim=0)
    tau_t = max(float(tau), 1e-6)
    w = torch.exp(-d_vals / tau_t)
    sum_w = torch.zeros((n_nodes,), dtype=dtype, device=device)
    sum_w.scatter_add_(0, src, w)
    has_nb = sum_w > 0
    Delta = torch.full((n_nodes,), float(delta_max), dtype=dtype, device=device)
    sm = -tau_t * torch.log(sum_w[has_nb].clamp(min=1e-30))
    Delta[has_nb] = torch.clamp(kappa * sm, float(delta_min), float(delta_max))
    return Delta


def _penetration_quad(p: torch.Tensor, c: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Pi: ReLU(1 - (p-c)^T Q (p-c))^2. p,c: [*,3], Q: [*,3,3]"""
    w = p - c
    phi = torch.einsum("...i,...ij,...j->...", w, Q, w)
    return F.relu(1.0 - phi).pow(2)


def _layer_pen_chunked(
    pairs: torch.Tensor,
    B: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    Delta: torch.Tensor,
    K_t: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    z_slice_min: float,
    z_slice_max: float,
    layer_norm_eps: float,
) -> torch.Tensor:
    """Directed layer-outside loss, averaged over 2P directed edges (IsoPressure 9.8).

    For each undirected pair (i,j), compute L_{i→j} and L_{j→i} with χ_out masking
    (only z outside [z_slice_min, z_slice_max] contributes), then
    per_pair = 0.5 * (L_{i→j} + L_{j→i}).

    All pairs are processed in one GPU pass (no pair-dimension chunking).
    """
    P = int(pairs.shape[0])
    if P == 0:
        return torch.zeros((0,), dtype=dtype, device=device)
    M = int(B.shape[1])
    Kt = int(max(1, K_t))
    MKt2 = M * Kt * 2
    n_vec = torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=device)
    k_frac = torch.arange(1, Kt + 1, device=device, dtype=dtype) / float(Kt)
    sign = torch.tensor([1.0, -1.0], dtype=dtype, device=device)
    z_lo = float(z_slice_min)
    z_hi = float(z_slice_max)
    norm_eps = float(layer_norm_eps)

    ia = pairs[:, 0]
    ib = pairs[:, 1]
    Ps = P
    t_ik = k_frac.unsqueeze(0) * Delta[ia].unsqueeze(1)
    t_jk = k_frac.unsqueeze(0) * Delta[ib].unsqueeze(1)

    pts_ij = B[ia][:, :, None, None, :] + t_ik[:, None, :, None, None] * sign[None, None, None, :, None] * n_vec
    z_ij = pts_ij[..., 2]
    chi_ij = ((z_ij < z_lo) | (z_ij > z_hi)).to(dtype).reshape(Ps, MKt2)
    w_ij = (pts_ij - c[ib][:, None, None, None, :]).reshape(Ps, MKt2, 3)
    Qw = torch.bmm(w_ij, Q[ib])
    pen_flat_ij = F.relu(1.0 - (w_ij * Qw).sum(dim=-1)).pow(2)
    numer_ij = (chi_ij * pen_flat_ij).sum(dim=1)
    denom_ij = chi_ij.sum(dim=1) + norm_eps
    L_ij = numer_ij / denom_ij

    pts_ji = B[ib][:, :, None, None, :] + t_jk[:, None, :, None, None] * sign[None, None, None, :, None] * n_vec
    z_ji = pts_ji[..., 2]
    chi_ji = ((z_ji < z_lo) | (z_ji > z_hi)).to(dtype).reshape(Ps, MKt2)
    w_ji = (pts_ji - c[ia][:, None, None, None, :]).reshape(Ps, MKt2, 3)
    Qw = torch.bmm(w_ji, Q[ia])
    pen_flat_ji = F.relu(1.0 - (w_ji * Qw).sum(dim=-1)).pow(2)
    numer_ji = (chi_ji * pen_flat_ji).sum(dim=1)
    denom_ji = chi_ji.sum(dim=1) + norm_eps
    L_ji = numer_ji / denom_ji

    return 0.5 * (L_ij + L_ji)


def _iso_pressure_per_node(Q: torch.Tensor, fro_eps: float) -> torch.Tensor:
    """L_iso per node: ||Q - α I||_F^2 / (||Q||_F^2 + ε), α = tr(Q)/3."""
    tr = torch.diagonal(Q, dim1=-2, dim2=-1).sum(dim=-1)
    alpha = tr / 3.0
    eye = torch.eye(3, dtype=Q.dtype, device=Q.device).unsqueeze(0).expand_as(Q)
    dev = Q - alpha.unsqueeze(-1).unsqueeze(-1) * eye
    num = (dev * dev).sum(dim=(-2, -1))
    den = (Q * Q).sum(dim=(-2, -1)) + float(fro_eps)
    return num / den


def _layer_loss_from_pairs(
    pairs: torch.Tensor,
    B: torch.Tensor,
    c: torch.Tensor,
    Q: torch.Tensor,
    Delta: torch.Tensor,
    K_t: int,
    n_surf: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    z_slice_min: float,
    z_slice_max: float,
    layer_norm_eps: float,
) -> torch.Tensor:
    """Mean over undirected pairs; each pair uses outside-slice directed layer loss."""
    per_pair = _layer_pen_chunked(
        pairs,
        B,
        c,
        Q,
        Delta,
        K_t,
        dtype,
        device,
        z_slice_min=z_slice_min,
        z_slice_max=z_slice_max,
        layer_norm_eps=layer_norm_eps,
    )
    if per_pair.numel() == 0:
        return torch.zeros((), dtype=dtype, device=device)
    return per_pair.mean()


def _ellipsoid_volume_from_q(q: torch.Tensor) -> torch.Tensor:
    evals = torch.linalg.eigvalsh(q)
    evals = torch.clamp(evals, min=1e-9)
    axes = torch.rsqrt(evals)
    return (4.0 / 3.0) * math.pi * axes[:, 0] * axes[:, 1] * axes[:, 2]


def _knud_thomsen_surface_abc(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    p: float = 1.6075,
) -> torch.Tensor:
    """Knud Thomsen ellipsoid surface area approximation; a,b,c are semi-axes (same units)."""
    p = float(p)
    ab = torch.clamp(a * b, min=1e-12)
    ac = torch.clamp(a * c, min=1e-12)
    bc = torch.clamp(b * c, min=1e-12)
    inner = (ab.pow(p) + ac.pow(p) + bc.pow(p)) / 3.0
    return (4.0 * math.pi) * inner.pow(1.0 / p)


def _grow_term_per_node(Q: torch.Tensor, mu: float, *, p_surface: float = 1.6075) -> torch.Tensor:
    """Legacy A - mu * V growth term. Retained for backward compatibility; the new method
    uses the single-parameter r_grow plateau form in ``_grow_platform_per_node``.
    """
    evals = torch.linalg.eigvalsh(Q)
    evals = torch.clamp(evals, min=1e-9)
    axes = torch.rsqrt(evals)
    a, b, c = axes[:, 0], axes[:, 1], axes[:, 2]
    A = _knud_thomsen_surface_abc(a, b, c, p=p_surface)
    V = (4.0 / 3.0) * math.pi * a * b * c
    return A - float(mu) * V


def _grow_platform_per_node(Q: torch.Tensor, r_grow: float) -> torch.Tensor:
    """Single-parameter plateau growth loss per node.

    r_eq_i = (3 V_i / 4 pi)^(1/3)
    L_i    = ReLU(1 - r_eq_i / r_grow)^2

    Penalises cells smaller than ``r_grow`` and vanishes beyond that plateau.
    """
    evals = torch.linalg.eigvalsh(Q)
    evals = torch.clamp(evals, min=1e-9)
    axes = torch.rsqrt(evals)
    a, b, c = axes[:, 0], axes[:, 1], axes[:, 2]
    volume = (4.0 / 3.0) * math.pi * a * b * c
    r_eq = torch.pow((3.0 * volume) / (4.0 * math.pi), 1.0 / 3.0)
    rg = max(float(r_grow), 1e-9)
    return F.relu(1.0 - r_eq / rg).pow(2)


def _axis_support_from_q(q: torch.Tensor, q_min: float, eps: float) -> torch.Tensor:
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


def _z_sep_penalty_per_pair(
    *,
    pairs: torch.Tensor,
    xy: torch.Tensor,
    z_nuc: torch.Tensor,
    tau_z: float,
    m_base: float,
    alpha: float,
) -> torch.Tensor:
    """Local neighborhood Z-separation penalty on undirected pairs.

    L_z-sep pair term:
      w_ij * ReLU((m_base + alpha * w_ij) - |z_i - z_j|)^2
    where
      w_ij = exp(-d_xy^2 / tau_z^2).
    """
    if pairs.numel() == 0:
        return torch.zeros((0,), dtype=xy.dtype, device=xy.device)
    i = pairs[:, 0]
    j = pairs[:, 1]
    dxy2 = (xy[i] - xy[j]).pow(2).sum(dim=1)
    tau2 = max(float(tau_z), 1e-6) ** 2
    w = torch.exp(-dxy2 / tau2)
    dz = (z_nuc[i] - z_nuc[j]).abs()
    margin = float(m_base) + float(alpha) * w
    return w * F.relu(margin - dz).pow(2)


def _loss_sep_support(
    pairs: torch.Tensor,
    c: torch.Tensor,
    Q_inv: torch.Tensor,
    dirs: torch.Tensor,
    margin_sep: float,
) -> torch.Tensor:
    """L_sep from max-direction gap with h(d)=sqrt(d^T Q^{-1} d)."""
    if pairs.numel() == 0:
        return torch.zeros((), dtype=c.dtype, device=c.device)
    i = pairs[:, 0]
    j = pairs[:, 1]
    ci = c[i]
    cj = c[j]
    v = dirs.to(device=c.device, dtype=c.dtype)
    Qi_inv = Q_inv[i]
    Qj_inv = Q_inv[j]
    # si[p,m] = sqrt(v_m^T Qi_inv[p] v_m)
    si = torch.sqrt(torch.clamp(torch.einsum("mi,pij,mj->pm", v, Qi_inv, v), min=1e-8))
    sj = torch.sqrt(torch.clamp(torch.einsum("mi,pij,mj->pm", v, Qj_inv, v), min=1e-8))
    pi = torch.matmul(ci, v.T)
    pj = torch.matmul(cj, v.T)
    hi, li = pi + si, pi - si
    hj, lj = pj + sj, pj - sj
    sep = torch.maximum(lj - hi, li - hj)
    smax = sep.max(dim=1).values
    return F.relu(float(margin_sep) - smax).pow(2).mean()


def losses_for_patch(
    sample: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    eps = 1e-6
    xy = sample["xy"]
    rho2d = sample["rho2d"]
    edge_src = sample["edge_src"]
    edge_dst = sample["edge_dst"]

    n = int(rho2d.shape[0])
    if n == 0:
        z = torch.zeros((0,), dtype=xy.dtype, device=xy.device)
        zero = z.sum()
        return {
            "loss": zero,
            "l_contain3d": zero,
            "l_ncr": zero,
            "l_iso": zero,
            "l_grow": zero,
            "l_sep": zero,
            "l_shift": zero,
            "l_zrange": zero,
            "l_zspread": zero,
            "l_layer": zero,
        }

    zcfg = cfg["elc_iso_radius_grow"]
    lcfg = zcfg["loss"]
    z_max = get_z_upper_bound(zcfg)
    shift = out["dxdy"]
    z_cell = out["z_cell_raw"]
    z_nuc = out["z_nuc_raw"]
    L = build_L(out["diag_raw"], out["off"], eps=float(zcfg["model"].get("diag_eps", 1e-3)))
    Q = build_Q(L, eps=float(zcfg["model"].get("q_eps", 1e-4)))

    contain_cfg = zcfg.get("contain3d", {})
    n_surf_c = int(contain_cfg.get("n_surf", 256))
    pts = _nucleus_surface_points_fibonacci(xy=xy, z_nuc=z_nuc, rho2d=rho2d, n_surf=n_surf_c)
    cxy = xy + shift
    c = torch.cat([cxy, z_cell.unsqueeze(1)], dim=1)
    w = pts - c.unsqueeze(1)
    phi = torch.einsum("nki,nij,nkj->nk", w, Q, w)
    l_contain3d = F.relu(phi - 1.0).pow(2).mean()

    a2d = _compute_a2d_from_rho(rho2d=rho2d)
    mean_rho = torch.mean(rho2d, dim=1).clamp(min=eps)
    v_nuc = (4.0 / 3.0) * mean_rho * a2d
    v_cell = _ellipsoid_volume_from_q(Q)
    eta = v_nuc / torch.clamp(v_cell, min=eps)
    eta_min = float(zcfg.get("ncr", {}).get("eta_min", 0.20))
    eta_max = float(zcfg.get("ncr", {}).get("eta_max", 0.50))
    l_ncr = (F.relu(eta_min - eta).pow(2) + F.relu(eta - eta_max).pow(2)).mean()
    iso_cfg = zcfg.get("iso_pressure", {})
    fro_eps = float(iso_cfg.get("fro_eps", lcfg.get("iso_fro_eps", 1e-6)))
    l_iso = _iso_pressure_per_node(Q, fro_eps=fro_eps).mean()

    grow_cfg = zcfg.get("grow", {})
    r_grow = float(grow_cfg.get("r_grow", 30.0))
    if bool(lcfg.get("compute_grow", True)):
        l_grow = _grow_platform_per_node(Q, r_grow=r_grow).mean()
    else:
        l_grow = torch.zeros((), dtype=Q.dtype, device=Q.device)

    z_min = float(zcfg.get("z_range", {}).get("z_min", 0.0))
    l_zrange = (F.relu(z_min - z_nuc).pow(2) + F.relu(z_nuc - z_max).pow(2)).mean()

    pcfg = zcfg.get("packing", {})
    n_surf_p = int(pcfg.get("n_surf", 256))
    dirs_p = fibonacci_sphere_cached(n_surf_p, device=xy.device, dtype=xy.dtype)
    B = _ellipsoid_surface_points(c, Q, dirs_p)
    pairs = unique_pairs(edge_src=edge_src, edge_dst=edge_dst)
    if pairs.numel() == 0:
        l_sep = torch.zeros((), dtype=xy.dtype, device=xy.device)
        l_layer = torch.zeros((), dtype=xy.dtype, device=xy.device)
        l_zspread = torch.zeros((), dtype=xy.dtype, device=xy.device)
    else:
        max_pairs = int(pcfg.get("max_pairs", lcfg.get("pair_max_pairs", 1024)))
        if pairs.shape[0] > max_pairs:
            pidx = torch.randperm(pairs.shape[0], device=pairs.device)[:max_pairs]
            pairs = pairs[pidx]

        zspread_cfg = zcfg.get("z_spread", {})
        tau_z = float(zspread_cfg.get("tau_z", 60.0))
        m_base = float(zspread_cfg.get("m_base", 2.0))
        alpha = float(zspread_cfg.get("alpha", 6.0))
        z_sep_pair = _z_sep_penalty_per_pair(
            pairs=pairs,
            xy=xy,
            z_nuc=z_nuc,
            tau_z=tau_z,
            m_base=m_base,
            alpha=alpha,
        )
        l_zspread = z_sep_pair.mean() if z_sep_pair.numel() > 0 else torch.zeros((), dtype=xy.dtype, device=xy.device)

        Q_inv = torch.linalg.inv(Q)
        margin_sep = float(pcfg.get("margin_sep", 0.2))
        l_sep = _loss_sep_support(pairs=pairs, c=c, Q_inv=Q_inv, dirs=dirs_p, margin_sep=margin_sep)

        lcfg_layer = zcfg.get("layer", {})
        kappa = float(lcfg_layer.get("kappa", 1.0))
        tau = float(lcfg_layer.get("tau", 1.0))
        delta_min = float(lcfg_layer.get("delta_min", 2.0))
        delta_max = float(lcfg_layer.get("delta_max", 60.0))
        K_t = int(lcfg_layer.get("K_t", 4))
        n_surf_l = int(lcfg_layer.get("n_surf", n_surf_p))
        dirs_l = fibonacci_sphere_cached(n_surf_l, device=xy.device, dtype=xy.dtype) if n_surf_l != n_surf_p else dirs_p
        B_l = _ellipsoid_surface_points(c, Q, dirs_l) if n_surf_l != n_surf_p else B

        Bi = B_l[pairs[:, 0]]
        Bj = B_l[pairs[:, 1]]
        pair_d = _pairwise_min_surface_dist(Bi, Bj)
        Delta = _compute_delta_per_node(
            pairs=pairs,
            pair_d=pair_d,
            n_nodes=n,
            kappa=kappa,
            tau=tau,
            delta_min=delta_min,
            delta_max=delta_max,
            dtype=xy.dtype,
            device=xy.device,
        )
        layer_norm_eps = float(lcfg_layer.get("norm_eps", 1e-6))
        l_layer = _layer_loss_from_pairs(
            pairs=pairs,
            B=B_l,
            c=c,
            Q=Q,
            Delta=Delta,
            K_t=K_t,
            n_surf=n_surf_l,
            dtype=xy.dtype,
            device=xy.device,
            z_slice_min=z_min,
            z_slice_max=z_max,
            layer_norm_eps=layer_norm_eps,
        )

    l_shift = shift.pow(2).sum(dim=1).mean()

    lam_iso = float(lcfg.get("lambda_iso", lcfg.get("lambda_axis", 0.2)))
    loss = (
        float(lcfg.get("lambda_contain3d", 1.0)) * l_contain3d
        + float(lcfg.get("lambda_ncr", 0.2)) * l_ncr
        + lam_iso * l_iso
        + float(lcfg.get("lambda_grow", 0.0)) * l_grow
        + float(lcfg.get("lambda_sep", 1.0)) * l_sep
        + float(lcfg.get("lambda_shift", 0.001)) * l_shift
        + float(lcfg.get("lambda_zrange", 0.02)) * l_zrange
        + float(lcfg.get("lambda_zspread", 0.05)) * l_zspread
        + float(lcfg.get("lambda_layer", 0.5)) * l_layer
    )
    return {
        "loss": loss,
        "l_contain3d": l_contain3d,
        "l_ncr": l_ncr,
        "l_iso": l_iso,
        "l_grow": l_grow,
        "l_sep": l_sep,
        "l_shift": l_shift,
        "l_zrange": l_zrange,
        "l_zspread": l_zspread,
        "l_layer": l_layer,
    }


def losses_for_merged(
    sample: Dict[str, torch.Tensor],
    out: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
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
            "l_iso": zero,
            "l_grow": zero,
            "l_sep": zero,
            "l_shift": zero,
            "l_zrange": zero,
            "l_zspread": zero,
            "l_layer": zero,
        }

    zcfg = cfg["elc_iso_radius_grow"]
    lcfg = zcfg["loss"]
    z_max = get_z_upper_bound(zcfg)
    shift = out["dxdy"]
    z_cell = out["z_cell_raw"]
    z_nuc = out["z_nuc_raw"]
    L = build_L(out["diag_raw"], out["off"], eps=float(zcfg["model"].get("diag_eps", 1e-3)))
    Q = build_Q(L, eps=float(zcfg["model"].get("q_eps", 1e-4)))

    contain_cfg = zcfg.get("contain3d", {})
    n_surf_c = int(contain_cfg.get("n_surf", 256))
    pts = _nucleus_surface_points_fibonacci(xy=xy, z_nuc=z_nuc, rho2d=rho2d, n_surf=n_surf_c)
    cxy = xy + shift
    c = torch.cat([cxy, z_cell.unsqueeze(1)], dim=1)
    w = pts - c.unsqueeze(1)
    phi = torch.einsum("nki,nij,nkj->nk", w, Q, w)
    contain_per_node = F.relu(phi - 1.0).pow(2).mean(dim=1)
    contain_per_patch = _segment_mean(contain_per_node, node_batch, n_batch)
    l_contain3d = contain_per_patch.mean()

    a2d = _compute_a2d_from_rho(rho2d=rho2d)
    mean_rho = torch.mean(rho2d, dim=1).clamp(min=eps)
    v_nuc = (4.0 / 3.0) * mean_rho * a2d
    v_cell = _ellipsoid_volume_from_q(Q)
    eta = v_nuc / torch.clamp(v_cell, min=eps)
    eta_min = float(zcfg.get("ncr", {}).get("eta_min", 0.20))
    eta_max = float(zcfg.get("ncr", {}).get("eta_max", 0.50))
    ncr_per_node = F.relu(eta_min - eta).pow(2) + F.relu(eta - eta_max).pow(2)
    ncr_per_patch = _segment_mean(ncr_per_node, node_batch, n_batch)
    l_ncr = ncr_per_patch.mean()
    iso_cfg = zcfg.get("iso_pressure", {})
    fro_eps = float(iso_cfg.get("fro_eps", lcfg.get("iso_fro_eps", 1e-6)))
    iso_per_node = _iso_pressure_per_node(Q, fro_eps=fro_eps)
    iso_per_patch = _segment_mean(iso_per_node, node_batch, n_batch)
    l_iso = iso_per_patch.mean()

    grow_cfg = zcfg.get("grow", {})
    r_grow = float(grow_cfg.get("r_grow", 30.0))
    if bool(lcfg.get("compute_grow", True)):
        grow_per_node = _grow_platform_per_node(Q, r_grow=r_grow)
        grow_per_patch = _segment_mean(grow_per_node, node_batch, n_batch)
        l_grow = grow_per_patch.mean()
    else:
        l_grow = torch.zeros((), dtype=Q.dtype, device=Q.device)

    z_min = float(zcfg.get("z_range", {}).get("z_min", 0.0))
    zrange_per_node = F.relu(z_min - z_nuc).pow(2) + F.relu(z_nuc - z_max).pow(2)
    zrange_per_patch = _segment_mean(zrange_per_node, node_batch, n_batch)
    l_zrange = zrange_per_patch.mean()

    pcfg = zcfg.get("packing", {})
    n_surf_p = int(pcfg.get("n_surf", 256))
    dirs_p = fibonacci_sphere_cached(n_surf_p, device=xy.device, dtype=xy.dtype)
    B = _ellipsoid_surface_points(c, Q, dirs_p)
    pairs = unique_pairs(edge_src=edge_src, edge_dst=edge_dst)
    if pairs.numel() == 0:
        l_sep = torch.zeros((), dtype=xy.dtype, device=xy.device)
        l_layer = torch.zeros((), dtype=xy.dtype, device=xy.device)
        l_zspread = torch.zeros((), dtype=xy.dtype, device=xy.device)
    else:
        max_pairs = int(pcfg.get("max_pairs", lcfg.get("pair_max_pairs", 1024)))
        if max_pairs > 0 and pairs.shape[0] > max_pairs:
            pidx = torch.randperm(pairs.shape[0], device=pairs.device)[:max_pairs]
            pairs = pairs[pidx]

        zspread_cfg = zcfg.get("z_spread", {})
        tau_z = float(zspread_cfg.get("tau_z", 60.0))
        m_base = float(zspread_cfg.get("m_base", 2.0))
        alpha = float(zspread_cfg.get("alpha", 6.0))
        z_sep_pair = _z_sep_penalty_per_pair(
            pairs=pairs,
            xy=xy,
            z_nuc=z_nuc,
            tau_z=tau_z,
            m_base=m_base,
            alpha=alpha,
        )
        pair_batch = node_batch[pairs[:, 0]]
        zsep_per_patch = _segment_mean(z_sep_pair, pair_batch, n_batch)
        l_zspread = zsep_per_patch.mean()

        Q_inv = torch.linalg.inv(Q)
        margin_sep = float(pcfg.get("margin_sep", 0.2))
        i = pairs[:, 0]
        j = pairs[:, 1]
        ci = c[i]
        cj = c[j]
        v = dirs_p
        Qi_inv = Q_inv[i]
        Qj_inv = Q_inv[j]
        si = torch.sqrt(torch.clamp(torch.einsum("mi,pij,mj->pm", v, Qi_inv, v), min=1e-8))
        sj = torch.sqrt(torch.clamp(torch.einsum("mi,pij,mj->pm", v, Qj_inv, v), min=1e-8))
        pi = torch.matmul(ci, v.T)
        pj = torch.matmul(cj, v.T)
        hi, li = pi + si, pi - si
        hj, lj = pj + sj, pj - sj
        sep = torch.maximum(lj - hi, li - hj)
        smax = sep.max(dim=1).values
        sep_pen = F.relu(float(margin_sep) - smax).pow(2)
        pair_batch = node_batch[i]
        sep_per_patch = _segment_mean(sep_pen, pair_batch, n_batch)
        l_sep = sep_per_patch.mean()

        lcfg_layer = zcfg.get("layer", {})
        kappa = float(lcfg_layer.get("kappa", 1.0))
        tau = float(lcfg_layer.get("tau", 1.0))
        delta_min = float(lcfg_layer.get("delta_min", 2.0))
        delta_max = float(lcfg_layer.get("delta_max", 60.0))
        K_t = int(lcfg_layer.get("K_t", 4))
        n_surf_l = int(lcfg_layer.get("n_surf", n_surf_p))
        dirs_l = fibonacci_sphere_cached(n_surf_l, device=xy.device, dtype=xy.dtype) if n_surf_l != n_surf_p else dirs_p
        B_l = _ellipsoid_surface_points(c, Q, dirs_l) if n_surf_l != n_surf_p else B

        Bi = B_l[pairs[:, 0]]
        Bj = B_l[pairs[:, 1]]
        pair_d = _pairwise_min_surface_dist(Bi, Bj)

        Delta = _compute_delta_per_node(
            pairs=pairs, pair_d=pair_d, n_nodes=n,
            kappa=kappa, tau=tau, delta_min=delta_min, delta_max=delta_max,
            dtype=xy.dtype, device=xy.device,
        )
        layer_norm_eps = float(lcfg_layer.get("norm_eps", 1e-6))
        layer_per_pair = _layer_pen_chunked(
            pairs,
            B_l,
            c,
            Q,
            Delta,
            K_t,
            xy.dtype,
            xy.device,
            z_slice_min=z_min,
            z_slice_max=z_max,
            layer_norm_eps=layer_norm_eps,
        )
        layer_mean_per_patch = _segment_mean(layer_per_pair, pair_batch, n_batch)
        l_layer = layer_mean_per_patch.mean()

    shift_per_node = shift.pow(2).sum(dim=1)
    shift_per_patch = _segment_mean(shift_per_node, node_batch, n_batch)
    l_shift = shift_per_patch.mean()

    lam_iso = float(lcfg.get("lambda_iso", lcfg.get("lambda_axis", 0.2)))
    loss = (
        float(lcfg.get("lambda_contain3d", 1.0)) * l_contain3d
        + float(lcfg.get("lambda_ncr", 0.2)) * l_ncr
        + lam_iso * l_iso
        + float(lcfg.get("lambda_grow", 0.0)) * l_grow
        + float(lcfg.get("lambda_sep", 1.0)) * l_sep
        + float(lcfg.get("lambda_shift", 0.001)) * l_shift
        + float(lcfg.get("lambda_zrange", 0.02)) * l_zrange
        + float(lcfg.get("lambda_zspread", 0.05)) * l_zspread
        + float(lcfg.get("lambda_layer", 0.5)) * l_layer
    )
    return {
        "loss": loss,
        "l_contain3d": l_contain3d,
        "l_ncr": l_ncr,
        "l_iso": l_iso,
        "l_grow": l_grow,
        "l_sep": l_sep,
        "l_shift": l_shift,
        "l_zrange": l_zrange,
        "l_zspread": l_zspread,
        "l_layer": l_layer,
    }
