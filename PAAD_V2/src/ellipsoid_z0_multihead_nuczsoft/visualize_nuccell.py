from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from .io import ensure_ellipsoid_z0_multihead_nuczsoft_dirs, resolve_image_path, resolve_run_root
from .visualize import render_overlay, sample_ellipsoid_surface, uv_sphere_mesh


def _interpolate_rho_periodic(rho2d: np.ndarray, theta_samples: int) -> np.ndarray:
    m = int(rho2d.shape[0])
    theta = np.linspace(0.0, 2.0 * math.pi, num=int(theta_samples), endpoint=False, dtype=np.float32)
    theta_idx = theta * (float(m) / (2.0 * math.pi))
    i0 = np.floor(theta_idx).astype(np.int64) % m
    i1 = (i0 + 1) % m
    w = theta_idx - np.floor(theta_idx)
    return (1.0 - w) * rho2d[i0] + w * rho2d[i1]


def sample_nucleus_surface_analytic(
    x_obs: float,
    y_obs: float,
    z_center: float,
    rho2d: np.ndarray,
    beta: float,
    theta_samples: int,
    s_samples: int,
) -> np.ndarray:
    rho2d = np.asarray(rho2d, dtype=np.float32)
    rho_theta = _interpolate_rho_periodic(rho2d=rho2d, theta_samples=int(max(8, theta_samples))).astype(np.float32)

    t_a = float(beta) * float(np.sqrt(max(np.mean(rho2d * rho2d), 1e-8)))
    theta = np.linspace(0.0, 2.0 * math.pi, num=int(max(8, theta_samples)), endpoint=False, dtype=np.float32)
    s = np.linspace(-1.0, 1.0, num=int(max(3, s_samples)), endpoint=True, dtype=np.float32)

    xy_scale = np.sqrt(np.maximum(1.0 - s * s, 0.0)).astype(np.float32)
    cos_t = np.cos(theta).astype(np.float32)
    sin_t = np.sin(theta).astype(np.float32)

    rho_grid = rho_theta[:, None] * xy_scale[None, :]
    x = float(x_obs) + rho_grid * cos_t[:, None]
    y = float(y_obs) + rho_grid * sin_t[:, None]
    z = float(z_center) + float(t_a) * s[None, :]
    z = np.repeat(z, repeats=theta.shape[0], axis=0)

    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    return verts


def _grid_faces(theta_samples: int, s_samples: int) -> np.ndarray:
    t = int(max(8, theta_samples))
    s = int(max(3, s_samples))
    faces: List[List[int]] = []

    def vid(i: int, j: int) -> int:
        return i * s + j

    for i in range(t):
        inext = (i + 1) % t
        for j in range(s - 1):
            a = vid(i, j)
            b = vid(inext, j)
            c = vid(i, j + 1)
            d = vid(inext, j + 1)
            faces.append([a, b, c])
            faces.append([c, b, d])
    return np.asarray(faces, dtype=np.int32)


def _write_panel_html(panel_path: Path, patch_id: str) -> None:
    panel_path.write_text(
        f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\" />
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
<title>{html.escape(patch_id)}</title>
<style>body {{ font-family: Arial,sans-serif; margin:16px; }} .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }} img {{ width:100%; border:1px solid #ddd; }} iframe {{ width:100%; height:700px; border:1px solid #ddd; }} .wide {{ grid-column:1 / span 2; }}</style>
</head><body>
<h2>{html.escape(patch_id)}</h2>
<div class=\"grid\"><div><h3>Raw Patch</h3><img src=\"raw.png\" alt=\"raw\" /></div>
<div><h3>Mask Edge + Centers</h3><img src=\"overlay.png\" alt=\"overlay\" /></div>
<div class=\"wide\"><h3>3D Cell + Nucleus (Analytic)</h3><iframe src=\"scene3d.html\"></iframe></div></div>
</body></html>
""",
        encoding="utf-8",
    )


def _write_index_html(index_path: Path, rows: Sequence[Dict[str, Any]], run_id: str) -> None:
    cards: List[str] = []
    for r in rows:
        pid = html.escape(str(r["patch_id"]))
        rel = html.escape(str(r.get("rel_dir", pid)))
        status = html.escape(str(r.get("status", "ok")))
        cards.append(
            f"""<div class=\"card\"><a href=\"{rel}/panel.html\"><img src=\"{rel}/raw.png\" alt=\"{pid}\" /></a>
<div class=\"meta\"><div><b>{pid}</b></div><div>status={status}</div><div><a href=\"{rel}/panel.html\">open panel</a></div></div></div>"""
        )
    index_path.write_text(
        f"""<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\" />
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
<title>PAAD_V2 Ellipsoid_Z0_MultiHead_NucZSoft Nucleus+Cell Visualizations - {html.escape(run_id)}</title>
<style>body {{ font-family: Arial,sans-serif; margin:16px; }} .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:14px; }} .card {{ border:1px solid #ddd; border-radius:8px; overflow:hidden; background:#fff; }} .card img {{ width:100%; display:block; }} .meta {{ padding:10px; font-size:13px; line-height:1.4; }}</style>
</head><body><h2>PAAD_V2 Ellipsoid_Z0_MultiHead_NucZSoft Nucleus+Cell Visualization Index ({html.escape(run_id)})</h2><div class=\"grid\">{''.join(cards)}</div></body></html>""",
        encoding="utf-8",
    )


def _render_scene3d_nuccell_html(
    df_patch: pd.DataFrame,
    sample_npz: Dict[str, np.ndarray],
    out_html: Path,
    patch_id: str,
    beta: float,
    theta_samples: int,
    s_samples: int,
    cell_opacity: float,
    nucleus_opacity: float,
    include_plotlyjs: str,
) -> Dict[str, int]:
    try:
        import plotly.graph_objects as go  # type: ignore
    except Exception as e:
        raise RuntimeError("plotly is required for visualize-ellipsoid-z0-multihead-nuczsoft-3d-nucell") from e

    traces = []
    sphere_verts, sphere_faces = uv_sphere_mesh(n_lat=18, n_lon=36)
    c_i = sphere_faces[:, 0].tolist()
    c_j = sphere_faces[:, 1].tolist()
    c_k = sphere_faces[:, 2].tolist()

    nuc_faces = _grid_faces(theta_samples=theta_samples, s_samples=s_samples)
    n_i = nuc_faces[:, 0].tolist()
    n_j = nuc_faces[:, 1].tolist()
    n_k = nuc_faces[:, 2].tolist()

    rho2d_all = np.asarray(sample_npz["rho2d"], dtype=np.float32)
    xy_all = np.asarray(sample_npz["xy"], dtype=np.float32)

    n_cell = 0
    n_nuc = 0

    for row in df_patch.itertuples(index=False):
        cell_id = int(row.cell_id)
        if cell_id < 0 or cell_id >= rho2d_all.shape[0]:
            continue

        z_cell = float(getattr(row, "z_cell_pred", getattr(row, "z_pred", 0.0)))
        center_cell = np.asarray([float(row.x_pred), float(row.y_pred), z_cell], dtype=np.float32)
        q = np.asarray(
            [
                [float(row.q11), float(row.q12), float(row.q13)],
                [float(row.q12), float(row.q22), float(row.q23)],
                [float(row.q13), float(row.q23), float(row.q33)],
            ],
            dtype=np.float32,
        )
        cell_verts = sample_ellipsoid_surface(center=center_cell, q=q, sphere_verts=sphere_verts)
        traces.append(
            go.Mesh3d(
                x=cell_verts[:, 0],
                y=cell_verts[:, 1],
                z=cell_verts[:, 2],
                i=c_i,
                j=c_j,
                k=c_k,
                opacity=float(cell_opacity),
                color="royalblue",
                showscale=False,
                name=f"cell_{cell_id}",
                hovertemplate="cell_id=" + str(cell_id) + "<extra></extra>",
            )
        )
        n_cell += 1

        x_obs = float(xy_all[cell_id, 0])
        y_obs = float(xy_all[cell_id, 1])
        rho2d = rho2d_all[cell_id]
        nuc_verts = sample_nucleus_surface_analytic(
            x_obs=x_obs,
            y_obs=y_obs,
            z_center=float(getattr(row, "z_nuc_pred", getattr(row, "z_pred", 0.0))),
            rho2d=rho2d,
            beta=beta,
            theta_samples=theta_samples,
            s_samples=s_samples,
        )
        traces.append(
            go.Mesh3d(
                x=nuc_verts[:, 0],
                y=nuc_verts[:, 1],
                z=nuc_verts[:, 2],
                i=n_i,
                j=n_j,
                k=n_k,
                opacity=float(nucleus_opacity),
                color="crimson",
                showscale=False,
                name=f"nucleus_{cell_id}",
                hovertemplate="nucleus_of=" + str(cell_id) + "<extra></extra>",
            )
        )
        n_nuc += 1

    if not traces:
        raise RuntimeError(f"no valid cell/nucleus surfaces for patch={patch_id}")

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Ellipsoid_Z0_MultiHead_NucZSoft Cell + Nucleus: {patch_id}",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        margin=dict(l=0, r=0, t=40, b=0),
        showlegend=False,
    )
    fig.write_html(str(out_html), include_plotlyjs=include_plotlyjs, full_html=True)
    return {"n_cells": int(n_cell), "n_nuclei": int(n_nuc)}


def run_visualize_ellipsoid_z0_multihead_nuczsoft_3d_nucell(cfg: Dict[str, Any], run_id: str, limit: int, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_ellipsoid_z0_multihead_nuczsoft_dirs(run_root)
    vis_root = dirs.root / "Visualizations_NucleusCell"
    vis_root.mkdir(parents=True, exist_ok=True)

    pred_path = dirs.predictions / "ellipsoid_z0_multihead_nuczsoft_cells.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"prediction file missing: {pred_path}")
    index_smoke_path = dirs.data / "index_smoke.parquet"
    if not index_smoke_path.exists():
        raise FileNotFoundError(f"smoke index missing: {index_smoke_path}")

    pred_df = pd.read_parquet(pred_path)
    index_df = pd.read_parquet(index_smoke_path)

    vcfg = cfg.get("ellipsoid_z0_multihead_nuczsoft", {}).get("visualization_nucell", {})
    contain_cfg = cfg.get("ellipsoid_z0_multihead_nuczsoft", {}).get("contain3d", {})
    beta = float(cfg.get("ellipsoid_z0_multihead_nuczsoft", {}).get("beta", 1.0))

    seed = int(cfg.get("seed", 42))
    limit_eff = int(limit) if int(limit) > 0 else int(vcfg.get("limit", 20))
    include_plotlyjs = str(vcfg.get("include_plotlyjs", "cdn"))
    cell_opacity = float(vcfg.get("cell_opacity", 0.28))
    nucleus_opacity = float(vcfg.get("nucleus_opacity", 0.55))
    theta_samples = int(contain_cfg.get("theta_samples", 72))
    s_samples = int(contain_cfg.get("s_samples", 17))

    patch_ids = index_df["patch_id"].astype(str).drop_duplicates().tolist()
    if not patch_ids:
        raise RuntimeError("no patch_id found in index_smoke.parquet")
    n = min(limit_eff, len(patch_ids))
    rng = np.random.default_rng(seed)
    pick = [patch_ids[int(i)] for i in np.sort(rng.choice(len(patch_ids), size=n, replace=False))]
    pd.DataFrame([{"order": i + 1, "patch_id": pid, "seed": seed, "limit": limit_eff} for i, pid in enumerate(pick)]).to_csv(
        vis_root / "selected_20.csv", index=False
    )

    index_map = index_df.drop_duplicates(subset=["patch_id"]).set_index("patch_id")
    summary_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, str]] = []

    for i, pid in enumerate(pick, start=1):
        patch_dir = vis_root / pid
        patch_dir.mkdir(parents=True, exist_ok=True)
        try:
            row = index_map.loc[pid]
            image_path = resolve_image_path(str(row["image_path"]))
            mask_path = Path(str(row["mask_path"]))
            sample_path = Path(str(row["sample_path"]))

            image = np.asarray(Image.open(image_path).convert("RGB"))
            mask = np.asarray(np.load(mask_path, allow_pickle=False), dtype=np.int32)
            if mask.ndim != 2:
                mask = np.squeeze(mask)
            sample_npz = np.load(sample_path, allow_pickle=False)

            sub = pred_df[pred_df["patch_id"].astype(str) == pid].reset_index(drop=True)
            if sub.empty:
                raise RuntimeError(f"no prediction rows for patch={pid}")

            centers = sub[["x_pred", "y_pred"]].to_numpy(dtype=np.float32)
            overlay = render_overlay(image=image, mask=mask, centers=centers)
            Image.fromarray(image.astype(np.uint8)).save(patch_dir / "raw.png")
            Image.fromarray(overlay.astype(np.uint8)).save(patch_dir / "overlay.png")

            cnt = _render_scene3d_nuccell_html(
                df_patch=sub,
                sample_npz=sample_npz,
                out_html=patch_dir / "scene3d.html",
                patch_id=pid,
                beta=beta,
                theta_samples=theta_samples,
                s_samples=s_samples,
                cell_opacity=cell_opacity,
                nucleus_opacity=nucleus_opacity,
                include_plotlyjs=include_plotlyjs,
            )
            _write_panel_html(patch_dir / "panel.html", pid)

            summary_rows.append(
                {
                    "patch_id": pid,
                    "rel_dir": pid,
                    "status": "ok",
                    "n_cells": int(cnt["n_cells"]),
                    "n_nuclei": int(cnt["n_nuclei"]),
                }
            )
            logger.info("visualize nucell patch %d/%d id=%s cells=%d nuclei=%d", i, len(pick), pid, cnt["n_cells"], cnt["n_nuclei"])
        except Exception as e:
            logger.exception("visualization nucell failed patch_id=%s", pid)
            fail_rows.append({"patch_id": pid, "error": str(e)})
            summary_rows.append({"patch_id": pid, "rel_dir": pid, "status": "failed"})

    pd.DataFrame(summary_rows).to_csv(vis_root / "visualize_summary.csv", index=False)
    pd.DataFrame(fail_rows, columns=["patch_id", "error"]).to_csv(vis_root / "visualize_failures.csv", index=False)
    _write_index_html(vis_root / "index.html", summary_rows, run_id)

    out = {
        "run_id": run_id,
        "visualizations_dir": str(vis_root),
        "selected_csv": str(vis_root / "selected_20.csv"),
        "summary_csv": str(vis_root / "visualize_summary.csv"),
        "failures_csv": str(vis_root / "visualize_failures.csv"),
        "n_selected": int(len(pick)),
        "n_failed": int(len(fail_rows)),
    }
    logger.info("visualize-ellipsoid-z0-multihead-nuczsoft-3d-nucell done selected=%d failed=%d", len(pick), len(fail_rows))
    return out
