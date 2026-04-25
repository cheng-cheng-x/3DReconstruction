from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .pipeline import _ensure_star_dirs, _resolve_image_path, _resolve_run_root


def _stable_int_from_str(s: str) -> int:
    x = 2166136261
    for b in s.encode("utf-8"):
        x = (x ^ b) * 16777619
        x &= 0xFFFFFFFF
    return int(x)


def _mask_boundaries(mask: np.ndarray) -> np.ndarray:
    b = np.zeros_like(mask, dtype=bool)
    b[1:, :] |= mask[1:, :] != mask[:-1, :]
    b[:-1, :] |= mask[:-1, :] != mask[1:, :]
    b[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    b[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    b &= mask > 0
    return b


def _render_overlay(image: np.ndarray, mask: np.ndarray, centers: np.ndarray) -> np.ndarray:
    base = Image.fromarray(image.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(base, mode="RGBA")
    b = _mask_boundaries(mask=mask)
    by, bx = np.where(b)
    for y, x in zip(by.tolist(), bx.tolist()):
        draw.point((int(x), int(y)), fill=(70, 255, 120, 220))
    for p in centers.tolist():
        x = float(p[0])
        y = float(p[1])
        draw.ellipse((x - 2.0, y - 2.0, x + 2.0, y + 2.0), fill=(255, 220, 40, 255))
    return np.asarray(base, dtype=np.uint8)


def _build_sphere_faces(dirs3d: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import ConvexHull  # type: ignore

        hull = ConvexHull(dirs3d.astype(np.float64))
        faces = np.asarray(hull.simplices, dtype=np.int32)
        if faces.ndim == 2 and faces.shape[1] == 3 and len(faces) > 0:
            return faces
    except Exception:
        pass
    # Fallback: no static faces available. Mesh3d will use convex hull at runtime.
    return np.zeros((0, 3), dtype=np.int32)


def _build_direction_neighbors(dirs3d: np.ndarray, faces: np.ndarray, k_fallback: int = 6) -> List[np.ndarray]:
    n = int(dirs3d.shape[0])
    if n <= 1:
        return [np.zeros((0,), dtype=np.int32) for _ in range(n)]
    adj: List[set] = [set() for _ in range(n)]
    if faces.size > 0:
        for tri in faces.tolist():
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            adj[a].update([b, c])
            adj[b].update([a, c])
            adj[c].update([a, b])
    else:
        d = np.sum((dirs3d[:, None, :] - dirs3d[None, :, :]) ** 2, axis=2)
        np.fill_diagonal(d, np.inf)
        k_eff = int(max(1, min(k_fallback, n - 1)))
        nn_idx = np.argpartition(d, kth=np.arange(k_eff), axis=1)[:, :k_eff]
        for i in range(n):
            adj[i].update(int(x) for x in nn_idx[i].tolist())
    out: List[np.ndarray] = []
    for i in range(n):
        if not adj[i]:
            out.append(np.zeros((0,), dtype=np.int32))
        else:
            out.append(np.asarray(sorted(adj[i]), dtype=np.int32))
    return out


def _smooth_radii(
    radii: np.ndarray,
    neighbors: List[np.ndarray],
    iters: int,
    lam: float,
    keep_mean: bool = True,
) -> np.ndarray:
    r = np.asarray(radii, dtype=np.float32).copy()
    if r.size == 0:
        return r
    iters_eff = int(max(0, iters))
    lam_eff = float(max(0.0, min(1.0, lam)))
    if iters_eff == 0 or lam_eff <= 0.0:
        return r
    mean0 = float(r.mean())
    for _ in range(iters_eff):
        r_new = r.copy()
        for i, nei in enumerate(neighbors):
            if nei.size == 0:
                continue
            m = float(r[nei].mean())
            r_new[i] = (1.0 - lam_eff) * r[i] + lam_eff * m
        r = r_new
    if keep_mean:
        mean1 = float(r.mean())
        if mean1 > 1e-8:
            r *= mean0 / mean1
    return np.maximum(r, 1e-3).astype(np.float32, copy=False)


def _color_for_cell(cell_id: int) -> str:
    # Stable pseudo-random vivid color per cell id.
    h = (_stable_int_from_str(str(cell_id)) % 360) / 360.0
    s = 0.65
    v = 0.95
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i %= 6
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return f"rgb({int(255*r)},{int(255*g)},{int(255*b)})"


def _render_scene3d_html(
    df_patch: pd.DataFrame,
    dirs3d: np.ndarray,
    faces: np.ndarray,
    out_html: Path,
    patch_id: str,
    surface_opacity: float,
    include_plotlyjs: str,
    max_cells_per_patch: int,
    seed: int,
    surface_smooth_iters: int,
    surface_smooth_lambda: float,
) -> Tuple[int, int]:
    try:
        import plotly.graph_objects as go  # type: ignore
    except Exception as e:
        raise RuntimeError("plotly is required for visualize-starconvex-3d") from e

    n_total = len(df_patch)
    df_show = df_patch.copy()
    if max_cells_per_patch > 0 and n_total > max_cells_per_patch:
        rng = np.random.default_rng(seed + (_stable_int_from_str(patch_id) % 100003))
        choose = rng.choice(n_total, size=max_cells_per_patch, replace=False)
        df_show = df_show.iloc[np.sort(choose)].reset_index(drop=True)

    traces = []
    use_faces = bool(faces.size > 0)
    neighbors = _build_direction_neighbors(dirs3d=dirs3d, faces=faces, k_fallback=6)
    ii = faces[:, 0].tolist() if use_faces else None
    jj = faces[:, 1].tolist() if use_faces else None
    kk = faces[:, 2].tolist() if use_faces else None
    for row in df_show.itertuples(index=False):
        radii = np.asarray(json.loads(str(row.radii_json)), dtype=np.float32)
        if radii.shape[0] != dirs3d.shape[0]:
            continue
        radii = _smooth_radii(
            radii=radii,
            neighbors=neighbors,
            iters=int(surface_smooth_iters),
            lam=float(surface_smooth_lambda),
            keep_mean=True,
        )
        center = np.asarray([float(row.x_pred), float(row.y_pred), float(row.z_pred)], dtype=np.float32)
        verts = center[None, :] + radii[:, None] * dirs3d
        kwargs: Dict[str, Any] = {
            "x": verts[:, 0],
            "y": verts[:, 1],
            "z": verts[:, 2],
            "opacity": float(surface_opacity),
            "color": _color_for_cell(int(row.cell_id)),
            "name": f"cell_{int(row.cell_id)}",
            "showscale": False,
            "hovertemplate": "cell_id="
            + str(int(row.cell_id))
            + "<br>x=%{x:.1f}<br>y=%{y:.1f}<br>z=%{z:.1f}<extra></extra>",
        }
        if use_faces:
            kwargs["i"] = ii
            kwargs["j"] = jj
            kwargs["k"] = kk
        else:
            kwargs["alphahull"] = 0
        traces.append(go.Mesh3d(**kwargs))

    if not traces:
        raise RuntimeError(f"no valid cell surfaces to render for patch={patch_id}")

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Star-Convex 3D Reconstruction: {patch_id}",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        showlegend=False,
    )
    fig.write_html(str(out_html), include_plotlyjs=include_plotlyjs, full_html=True)
    return len(df_show), n_total


def _write_panel_html(panel_path: Path, patch_id: str) -> None:
    content = f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>{html.escape(patch_id)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 16px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    img {{ width: 100%; border: 1px solid #ddd; }}
    iframe {{ width: 100%; height: 620px; border: 1px solid #ddd; }}
    .wide {{ grid-column: 1 / span 2; }}
  </style>
</head>
<body>
  <h2>{html.escape(patch_id)}</h2>
  <div class=\"grid\">
    <div>
      <h3>Raw Patch</h3>
      <img src=\"raw.png\" alt=\"raw\" />
    </div>
    <div>
      <h3>Mask Edge + Centers</h3>
      <img src=\"overlay.png\" alt=\"overlay\" />
    </div>
    <div class=\"wide\">
      <h3>Star-Convex 3D Surface</h3>
      <iframe src=\"scene3d.html\"></iframe>
    </div>
  </div>
</body>
</html>
"""
    panel_path.write_text(content, encoding="utf-8")


def _write_index_html(index_path: Path, rows: Sequence[Dict[str, Any]], run_id: str) -> None:
    cards: List[str] = []
    for r in rows:
        patch_id = html.escape(str(r["patch_id"]))
        rel = html.escape(str(r.get("rel_dir", patch_id)))
        status = html.escape(str(r.get("status", "ok")))
        n_cells = html.escape(str(r.get("n_cells", "")))
        n_rendered = html.escape(str(r.get("n_cells_rendered", "")))
        mean_z = html.escape(str(r.get("mean_z", "")))
        cards.append(
            f"""
<div class=\"card\">
  <a href=\"{rel}/panel.html\"><img src=\"{rel}/raw.png\" alt=\"{patch_id}\" /></a>
  <div class=\"meta\">
    <div><b>{patch_id}</b></div>
    <div>status={status}</div>
    <div>n_cells={n_cells} rendered={n_rendered} mean_z={mean_z}</div>
    <div><a href=\"{rel}/panel.html\">open panel</a></div>
  </div>
</div>
"""
        )
    content = f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>PAAD_V2 StarConvex Visualizations - {html.escape(run_id)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 16px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 14px; }}
    .card {{ border: 1px solid #ddd; border-radius: 8px; overflow: hidden; background: #fff; }}
    .card img {{ width: 100%; display: block; }}
    .meta {{ padding: 10px; font-size: 13px; line-height: 1.4; }}
  </style>
</head>
<body>
  <h2>PAAD_V2 StarConvex Visualization Index ({html.escape(run_id)})</h2>
  <div class=\"grid\">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    index_path.write_text(content, encoding="utf-8")


def _sample_patch_ids(index_df: pd.DataFrame, limit: int, seed: int) -> List[str]:
    patch_ids = index_df["patch_id"].astype(str).drop_duplicates().tolist()
    if not patch_ids:
        return []
    n = min(int(limit), len(patch_ids))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(patch_ids), size=n, replace=False)
    return [patch_ids[int(i)] for i in np.sort(idx)]


def run_visualize_starconvex_3d(cfg: Dict[str, Any], run_id: str, limit: int, logger) -> Dict[str, Any]:
    run_root = _resolve_run_root(cfg=cfg, run_id=run_id)
    dirs = _ensure_star_dirs(run_root=run_root)
    vis_root = dirs.root / "Visualizations"
    vis_root.mkdir(parents=True, exist_ok=True)

    pred_path = dirs.predictions / "starconvex_cells.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"prediction file missing: {pred_path}")
    index_smoke_path = dirs.data / "index_smoke.parquet"
    if not index_smoke_path.exists():
        raise FileNotFoundError(f"smoke index missing: {index_smoke_path}")
    dirs3d_path = dirs.root / "dirs3d.npy"
    if not dirs3d_path.exists():
        raise FileNotFoundError(f"dirs3d missing: {dirs3d_path}")

    pred_df = pd.read_parquet(pred_path)
    index_df = pd.read_parquet(index_smoke_path)
    dirs3d = np.asarray(np.load(dirs3d_path, allow_pickle=False), dtype=np.float32)
    if dirs3d.ndim != 2 or dirs3d.shape[1] != 3:
        raise RuntimeError(f"invalid dirs3d shape: {dirs3d.shape}")
    faces = _build_sphere_faces(dirs3d=dirs3d)

    vis_cfg = cfg.get("starconvex", {}).get("visualization", {})
    seed = int(cfg.get("seed", 42))
    limit_eff = int(limit) if int(limit) > 0 else int(vis_cfg.get("limit", 20))
    surface_opacity = float(vis_cfg.get("surface_opacity", 0.68))
    include_plotlyjs = str(vis_cfg.get("include_plotlyjs", "cdn"))
    max_cells_per_patch = int(vis_cfg.get("max_cells_per_patch", 0))
    surface_smooth_iters = int(vis_cfg.get("surface_smooth_iters", 4))
    surface_smooth_lambda = float(vis_cfg.get("surface_smooth_lambda", 0.45))

    patch_ids = _sample_patch_ids(index_df=index_df, limit=limit_eff, seed=seed)
    if not patch_ids:
        raise RuntimeError("no patch_id found in index_smoke.parquet")
    selected_df = pd.DataFrame(
        [{"order": i + 1, "patch_id": pid, "seed": seed, "limit": limit_eff} for i, pid in enumerate(patch_ids)],
        columns=["order", "patch_id", "seed", "limit"],
    )
    selected_df.to_csv(vis_root / "selected_20.csv", index=False)

    index_map = index_df.drop_duplicates(subset=["patch_id"]).set_index("patch_id")
    summary_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, str]] = []
    for i, pid in enumerate(patch_ids, start=1):
        patch_dir = vis_root / pid
        patch_dir.mkdir(parents=True, exist_ok=True)
        try:
            if pid not in index_map.index:
                raise KeyError(f"patch_id not in index_smoke: {pid}")
            row = index_map.loc[pid]
            image_path = _resolve_image_path(str(row["image_path"]))
            mask_path = Path(str(row["mask_path"]))
            if not image_path.exists():
                raise FileNotFoundError(f"image missing: {image_path}")
            if not mask_path.exists():
                raise FileNotFoundError(f"mask missing: {mask_path}")
            image = np.asarray(Image.open(image_path).convert("RGB"))
            mask = np.asarray(np.load(mask_path, allow_pickle=False), dtype=np.int32)
            if mask.ndim != 2:
                mask = np.squeeze(mask)
            if mask.ndim != 2:
                raise RuntimeError(f"mask shape invalid for patch={pid}: {mask.shape}")

            sub = pred_df[pred_df["patch_id"].astype(str) == pid].reset_index(drop=True)
            if sub.empty:
                raise RuntimeError(f"no prediction rows for patch={pid}")
            centers = sub[["x_pred", "y_pred"]].to_numpy(dtype=np.float32)
            overlay = _render_overlay(image=image, mask=mask, centers=centers)
            Image.fromarray(image.astype(np.uint8)).save(patch_dir / "raw.png")
            Image.fromarray(overlay.astype(np.uint8)).save(patch_dir / "overlay.png")

            n_show, n_total = _render_scene3d_html(
                df_patch=sub,
                dirs3d=dirs3d,
                faces=faces,
                out_html=patch_dir / "scene3d.html",
                patch_id=pid,
                surface_opacity=surface_opacity,
                include_plotlyjs=include_plotlyjs,
                max_cells_per_patch=max_cells_per_patch,
                seed=seed,
                surface_smooth_iters=surface_smooth_iters,
                surface_smooth_lambda=surface_smooth_lambda,
            )
            _write_panel_html(panel_path=patch_dir / "panel.html", patch_id=pid)
            summary_rows.append(
                {
                    "patch_id": pid,
                    "rel_dir": pid,
                    "status": "ok",
                    "n_cells": int(n_total),
                    "n_cells_rendered": int(n_show),
                    "mean_z": round(float(sub["z_pred"].mean()), 6),
                    "std_z": round(float(sub["z_pred"].std(ddof=0)), 6),
                }
            )
            logger.info("visualize patch %d/%d id=%s n_cells=%d rendered=%d", i, len(patch_ids), pid, n_total, n_show)
        except Exception as e:
            logger.exception("visualization failed patch_id=%s", pid)
            fail_rows.append({"patch_id": pid, "error": str(e)})
            summary_rows.append({"patch_id": pid, "rel_dir": pid, "status": "failed"})

    pd.DataFrame(
        summary_rows,
        columns=["patch_id", "rel_dir", "status", "n_cells", "n_cells_rendered", "mean_z", "std_z"],
    ).to_csv(vis_root / "visualize_summary.csv", index=False)
    pd.DataFrame(fail_rows, columns=["patch_id", "error"]).to_csv(vis_root / "visualize_failures.csv", index=False)
    _write_index_html(index_path=vis_root / "index.html", rows=summary_rows, run_id=run_id)
    out = {
        "run_id": run_id,
        "visualizations_dir": str(vis_root),
        "selected_csv": str(vis_root / "selected_20.csv"),
        "summary_csv": str(vis_root / "visualize_summary.csv"),
        "failures_csv": str(vis_root / "visualize_failures.csv"),
        "n_selected": int(len(patch_ids)),
        "n_failed": int(len(fail_rows)),
    }
    logger.info("visualize-starconvex-3d done selected=%d failed=%d", len(patch_ids), len(fail_rows))
    return out
