from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


class ZarrWriter:
    def __init__(
        self,
        root: Path,
        compressor_name: str = "zstd",
        clevel: int = 5,
        flow_dtype: str = "float32",
        zarr_write_mode: str = "baseline",
    ) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            import zarr
            from numcodecs import Blosc
        except Exception as e:
            raise RuntimeError("zarr/numcodecs is required for Cellpose full intermediate storage") from e

        self.zarr = zarr
        self.Blosc = Blosc
        self.compressor = Blosc(cname=compressor_name, clevel=clevel, shuffle=Blosc.BITSHUFFLE)
        self.group = zarr.open_group(str(self.root), mode="a")
        self.flow_dtype = np.float16 if str(flow_dtype).lower() == "float16" else np.float32
        self.flow_dtype_name = "float16" if self.flow_dtype == np.float16 else "float32"
        self.zarr_write_mode = str(zarr_write_mode)

    @staticmethod
    def _choose_mask_dtype(mask: np.ndarray):
        max_label = int(np.max(mask)) if mask.size > 0 else 0
        if max_label <= 65535:
            return np.uint16, "uint16"
        return np.uint32, "uint32"

    def _write_array(self, parent, name: str, arr: Optional[np.ndarray], chunks: Optional[tuple] = None) -> Optional[tuple]:
        if arr is None:
            return None
        a = np.asarray(arr)
        if chunks is None:
            if a.ndim == 2:
                chunks = (min(512, a.shape[0]), min(512, a.shape[1]))
            elif a.ndim == 3:
                chunks = (1, min(512, a.shape[1]), min(512, a.shape[2]))
            else:
                chunks = a.shape
        try:
            parent.array(name, a, chunks=chunks, compressor=self.compressor, overwrite=True)
        except Exception:
            # zarr API compatibility fallback
            parent.create_dataset(name, data=a, chunks=chunks, compressor=self.compressor, overwrite=True)
        return tuple(a.shape)

    def write_patch(self, patch_id: str, mask: np.ndarray, flows: Any = None, styles: Any = None, diams: Any = None) -> Dict[str, Any]:
        key = patch_id.replace("/", "__")
        g = self.group.require_group(key)

        mask_dtype, mask_dtype_name = self._choose_mask_dtype(mask)
        mask_shape = self._write_array(g, "mask", np.asarray(mask, dtype=mask_dtype))

        flow_shape = None
        if flows is not None:
            if isinstance(flows, (list, tuple)):
                for i, f in enumerate(flows):
                    f_arr = np.asarray(f, dtype=self.flow_dtype)
                    self._write_array(g, f"flows_{i}", f_arr)
                    if i == 0:
                        flow_shape = tuple(f_arr.shape)
            else:
                f_arr = np.asarray(flows, dtype=self.flow_dtype)
                self._write_array(g, "flows", f_arr)
                flow_shape = tuple(f_arr.shape)

        if styles is not None:
            self._write_array(g, "styles", np.asarray(styles, dtype=self.flow_dtype))

        if diams is not None:
            self._write_array(g, "diams", np.asarray(diams, dtype=self.flow_dtype))

        return {
            "zarr_key": key,
            "mask_shape": mask_shape,
            "flow_shape": flow_shape,
            "flow_dtype": self.flow_dtype_name,
            "mask_dtype": mask_dtype_name,
            "zarr_write_mode": self.zarr_write_mode,
        }
