"""BRACS downstream analysis: nucleus-to-cytoplasm ratio (N:C) for RoI tiles.

This module consumes:
- Graph samples (.npz) built from Cellpose masks (rho2d, mask_area, patch_id, ...)
- Model predicate outputs (.npz) from elc_iso_radius_grow (diag_raw, off, ...)
and produces per-nucleus N:C tables + plots.
"""

