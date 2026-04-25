from __future__ import annotations

from typing import Dict, List, Tuple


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
