from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .io import ensure_ellipsoid_z0_multihead_nuczsoft_dirs, resolve_image_path, resolve_run_root


def fibonacci_sphere_np(k: int) -> np.ndarray:
    k = int(max(8, k))
    i = np.arange(k, dtype=np.float64)
    phi = (1.0 + np.sqrt(5.0)) * 0.5
    z = 1.0 - 2.0 * (i + 0.5) / float(k)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    theta = 2.0 * np.pi * i / phi
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def build_faces(dirs3d: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import ConvexHull  # type: ignore

        hull = ConvexHull(dirs3d.astype(np.float64))
        faces = np.asarray(hull.simplices, dtype=np.int32)
        if faces.ndim == 2 and faces.shape[1] == 3 and len(faces) > 0:
            return faces
    except Exception:
        pass
    return np.zeros((0, 3), dtype=np.int32)


def mask_boundaries(mask: np.ndarray) -> np.ndarray:
    b = np.zeros_like(mask, dtype=bool)
    b[1:, :] |= mask[1:, :] != mask[:-1, :]
    b[:-1, :] |= mask[:-1, :] != mask[1:, :]
    b[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    b[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    b &= mask > 0
    return b


def render_overlay(image: np.ndarray, mask: np.ndarray, centers: np.ndarray) -> np.ndarray:
    base = Image.fromarray(image.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(base, mode="RGBA")
    b = mask_boundaries(mask)
    by, bx = np.where(b)
    for y, x in zip(by.tolist(), bx.tolist()):
        draw.point((int(x), int(y)), fill=(70, 255, 120, 220))
    for p in centers.tolist():
        x, y = float(p[0]), float(p[1])
        draw.ellipse((x - 2.0, y - 2.0, x + 2.0, y + 2.0), fill=(255, 220, 40, 255))
    return np.asarray(base, dtype=np.uint8)


def uv_sphere_mesh(n_lat: int = 18, n_lon: int = 36) -> Tuple[np.ndarray, np.ndarray]:
    n_lat = int(max(6, n_lat))
    n_lon = int(max(12, n_lon))
    verts: List[List[float]] = []
    # north pole
    verts.append([0.0, 0.0, 1.0])
    # rings
    for i in range(1, n_lat):
        theta = math.pi * i / n_lat
        st = math.sin(theta)
        ct = math.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            verts.append([st * math.cos(phi), st * math.sin(phi), ct])
    # south pole
    verts.append([0.0, 0.0, -1.0])

    def idx_ring(i: int, j: int) -> int:
        # i in [1, n_lat-1], j in [0, n_lon-1]
        return 1 + (i - 1) * n_lon + (j % n_lon)

    tri: List[List[int]] = []
    north = 0
    south = len(verts) - 1
    # top cap
    for j in range(n_lon):
        tri.append([north, idx_ring(1, j), idx_ring(1, j + 1)])
    # middle strips
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a = idx_ring(i, j)
            b = idx_ring(i, j + 1)
            c = idx_ring(i + 1, j)
            d = idx_ring(i + 1, j + 1)
            tri.append([a, c, b])
            tri.append([b, c, d])
    # bottom cap
    for j in range(n_lon):
        tri.append([south, idx_ring(n_lat - 1, j + 1), idx_ring(n_lat - 1, j)])
    return np.asarray(verts, dtype=np.float32), np.asarray(tri, dtype=np.int32)


def sample_ellipsoid_surface(center: np.ndarray, q: np.ndarray, sphere_verts: np.ndarray) -> np.ndarray:
    # Ellipsoid from (p-c)^T Q (p-c) <= 1
    # Q = R diag(lambda) R^T, semi-axes = 1/sqrt(lambda)
    q_sym = 0.5 * (q + q.T)
    evals, evecs = np.linalg.eigh(q_sym.astype(np.float64))
    evals = np.clip(evals, 1e-8, None)
    axes = (1.0 / np.sqrt(evals)).astype(np.float32)
    local = sphere_verts * axes[None, :]
    world = local @ evecs.T.astype(np.float32)
    return center[None, :] + world


def render_scene3d_html(
    df_patch: pd.DataFrame,
    out_html: Path,
    patch_id: str,
    dirs3d: np.ndarray,
    faces: np.ndarray,
    surface_opacity: float,
    include_plotlyjs: str,
) -> Tuple[int, int]:
    try:
        import plotly.graph_objects as go  # type: ignore
    except Exception as e:
        raise RuntimeError("plotly is required for visualize-ellipsoid-3d") from e

    traces = []
    sphere_verts, sphere_faces = uv_sphere_mesh(
        n_lat=18,
        n_lon=max(24, int(math.sqrt(max(64, dirs3d.shape[0] * 4)))),
    )
    ii = sphere_faces[:, 0].tolist()
    jj = sphere_faces[:, 1].tolist()
    kk = sphere_faces[:, 2].tolist()

    for row in df_patch.itertuples(index=False):
        z_cell = float(getattr(row, "z_cell_pred", getattr(row, "z_pred", 0.0)))
        center = np.asarray([float(row.x_pred), float(row.y_pred), z_cell], dtype=np.float32)
        q = np.asarray(
            [
                [float(row.q11), float(row.q12), float(row.q13)],
                [float(row.q12), float(row.q22), float(row.q23)],
                [float(row.q13), float(row.q23), float(row.q33)],
            ],
            dtype=np.float32,
        )
        verts = sample_ellipsoid_surface(center=center, q=q, sphere_verts=sphere_verts)
        kwargs: Dict[str, Any] = {
            "x": verts[:, 0],
            "y": verts[:, 1],
            "z": verts[:, 2],
            "opacity": float(surface_opacity),
            "showscale": False,
            "name": f"cell_{int(row.cell_id)}",
            "hovertemplate": "cell_id=" + str(int(row.cell_id)) + "<br>x=%{x:.1f}<br>y=%{y:.1f}<br>z=%{z:.1f}<extra></extra>",
        }
        kwargs["i"] = ii
        kwargs["j"] = jj
        kwargs["k"] = kk
        traces.append(go.Mesh3d(**kwargs))

    if not traces:
        raise RuntimeError(f"no valid ellipsoid surfaces for patch={patch_id}")

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Ellipsoid 3D Reconstruction: {patch_id}",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        margin=dict(l=0, r=0, t=40, b=0),
        showlegend=False,
    )
    fig.write_html(str(out_html), include_plotlyjs=include_plotlyjs, full_html=True)
    return len(df_patch), len(df_patch)


def write_panel_html(panel_path: Path, patch_id: str) -> None:
    panel_path.write_text(
        f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\" />
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
<title>{html.escape(patch_id)}</title>
<style>body {{ font-family: Arial,sans-serif; margin:16px; }} .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }} img {{ width:100%; border:1px solid #ddd; }} iframe {{ width:100%; height:620px; border:1px solid #ddd; }} .wide {{ grid-column:1 / span 2; }}</style>
</head><body>
<h2>{html.escape(patch_id)}</h2>
<div class=\"grid\"><div><h3>Raw Patch</h3><img src=\"raw.png\" alt=\"raw\" /></div>
<div><h3>Mask Edge + Centers</h3><img src=\"overlay.png\" alt=\"overlay\" /></div>
<div class=\"wide\"><h3>Ellipsoid 3D Surface</h3><iframe src=\"scene3d.html\"></iframe></div></div>
</body></html>
""",
        encoding="utf-8",
    )


def write_index_html(index_path: Path, rows: Sequence[Dict[str, Any]], run_id: str) -> None:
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
<title>PAAD_V2 Ellipsoid Visualizations - {html.escape(run_id)}</title>
<style>body {{ font-family: Arial,sans-serif; margin:16px; }} .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:14px; }} .card {{ border:1px solid #ddd; border-radius:8px; overflow:hidden; background:#fff; }} .card img {{ width:100%; display:block; }} .meta {{ padding:10px; font-size:13px; line-height:1.4; }}</style>
</head><body><h2>PAAD_V2 Ellipsoid Visualization Index ({html.escape(run_id)})</h2><div class=\"grid\">{''.join(cards)}</div></body></html>""",
        encoding="utf-8",
    )


def run_visualize_ellipsoid_z0_multihead_nuczsoft_3d(cfg: Dict[str, Any], run_id: str, limit: int, logger) -> Dict[str, Any]:
    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_ellipsoid_z0_multihead_nuczsoft_dirs(run_root)
    vis_root = dirs.visualizations
    vis_root.mkdir(parents=True, exist_ok=True)

    pred_path = dirs.predictions / "ellipsoid_z0_multihead_nuczsoft_cells.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"prediction file missing: {pred_path}")
    index_smoke_path = dirs.data / "index_smoke.parquet"
    if not index_smoke_path.exists():
        raise FileNotFoundError(f"smoke index missing: {index_smoke_path}")

    pred_df = pd.read_parquet(pred_path)
    index_df = pd.read_parquet(index_smoke_path)
    vcfg = cfg.get("ellipsoid_z0_multihead_nuczsoft", {}).get("visualization", {})
    seed = int(cfg.get("seed", 42))
    limit_eff = int(limit) if int(limit) > 0 else int(vcfg.get("limit", 20))
    surface_opacity = float(vcfg.get("surface_opacity", 0.65))
    include_plotlyjs = str(vcfg.get("include_plotlyjs", "cdn"))
    dirs3d = fibonacci_sphere_np(int(vcfg.get("directions_3d", 162)))
    faces = build_faces(dirs3d)

    patch_ids = index_df["patch_id"].astype(str).drop_duplicates().tolist()
    if not patch_ids:
        raise RuntimeError("no patch_id found in index_smoke.parquet")
    n = min(limit_eff, len(patch_ids))
    rng = np.random.default_rng(seed)
    pick = [patch_ids[int(i)] for i in np.sort(rng.choice(len(patch_ids), size=n, replace=False))]
    pd.DataFrame([{"order": i + 1, "patch_id": pid, "seed": seed, "limit": limit_eff} for i, pid in enumerate(pick)]).to_csv(vis_root / "selected_20.csv", index=False)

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
            image = np.asarray(Image.open(image_path).convert("RGB"))
            mask = np.asarray(np.load(mask_path, allow_pickle=False), dtype=np.int32)
            if mask.ndim != 2:
                mask = np.squeeze(mask)
            sub = pred_df[pred_df["patch_id"].astype(str) == pid].reset_index(drop=True)
            if sub.empty:
                raise RuntimeError(f"no prediction rows for patch={pid}")
            centers = sub[["x_pred", "y_pred"]].to_numpy(dtype=np.float32)
            overlay = render_overlay(image=image, mask=mask, centers=centers)
            Image.fromarray(image.astype(np.uint8)).save(patch_dir / "raw.png")
            Image.fromarray(overlay.astype(np.uint8)).save(patch_dir / "overlay.png")
            n_show, n_total = render_scene3d_html(
                df_patch=sub,
                out_html=patch_dir / "scene3d.html",
                patch_id=pid,
                dirs3d=dirs3d,
                faces=faces,
                surface_opacity=surface_opacity,
                include_plotlyjs=include_plotlyjs,
            )
            write_panel_html(patch_dir / "panel.html", pid)
            summary_rows.append({"patch_id": pid, "rel_dir": pid, "status": "ok", "n_cells": int(n_total), "n_cells_rendered": int(n_show)})
            logger.info("visualize patch %d/%d id=%s n_cells=%d", i, len(pick), pid, n_total)
        except Exception as e:
            logger.exception("visualization failed patch_id=%s", pid)
            fail_rows.append({"patch_id": pid, "error": str(e)})
            summary_rows.append({"patch_id": pid, "rel_dir": pid, "status": "failed"})

    pd.DataFrame(summary_rows).to_csv(vis_root / "visualize_summary.csv", index=False)
    pd.DataFrame(fail_rows, columns=["patch_id", "error"]).to_csv(vis_root / "visualize_failures.csv", index=False)
    write_index_html(vis_root / "index.html", summary_rows, run_id)
    out = {
        "run_id": run_id,
        "visualizations_dir": str(vis_root),
        "selected_csv": str(vis_root / "selected_20.csv"),
        "summary_csv": str(vis_root / "visualize_summary.csv"),
        "failures_csv": str(vis_root / "visualize_failures.csv"),
        "n_selected": int(len(pick)),
        "n_failed": int(len(fail_rows)),
    }
    logger.info("visualize-ellipsoid-z0-multihead-nuczsoft-3d done selected=%d failed=%d", len(pick), len(fail_rows))
    return out
