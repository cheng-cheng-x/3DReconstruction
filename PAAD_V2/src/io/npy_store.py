from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


class NpyWriter:
    def __init__(
        self,
        masks_root: Path,
        flows_root: Path,
        flow_dtype: str = "float16",
        keep_flows: bool = True,
        keep_styles: bool = False,
        save_mode: str = "parquet_npy_fast",
    ) -> None:
        self.masks_root = masks_root
        self.flows_root = flows_root
        self.masks_root.mkdir(parents=True, exist_ok=True)
        self.flows_root.mkdir(parents=True, exist_ok=True)
        self.flow_dtype = np.float16 if str(flow_dtype).lower() == "float16" else np.float32
        self.flow_dtype_name = "float16" if self.flow_dtype == np.float16 else "float32"
        self.keep_flows = bool(keep_flows)
        self.keep_styles = bool(keep_styles)
        self.save_mode = str(save_mode)

    @staticmethod
    def _choose_mask_dtype(mask: np.ndarray):
        max_label = int(np.max(mask)) if mask.size > 0 else 0
        if max_label <= 65535:
            return np.uint16, "uint16"
        return np.uint32, "uint32"

    @staticmethod
    def _extract_flow_main(flows: Any) -> Optional[np.ndarray]:
        if flows is None:
            return None
        if isinstance(flows, (list, tuple)):
            if len(flows) == 0:
                return None
            return np.asarray(flows[0])
        return np.asarray(flows)

    def write_patch(self, patch_id: str, mask: np.ndarray, flows: Any = None) -> Dict[str, Any]:
        safe = patch_id.replace("/", "__")
        mask_dtype, mask_dtype_name = self._choose_mask_dtype(mask)
        mask_arr = np.asarray(mask, dtype=mask_dtype)
        mask_path = self.masks_root / f"{safe}.npy"
        np.save(mask_path, mask_arr, allow_pickle=False)

        flow_path = ""
        flow_shape = None
        if self.keep_flows:
            flow_main = self._extract_flow_main(flows)
            if flow_main is not None:
                flow_arr = np.asarray(flow_main, dtype=self.flow_dtype)
                p = self.flows_root / f"{safe}.npy"
                np.save(p, flow_arr, allow_pickle=False)
                flow_path = str(p)
                flow_shape = tuple(flow_arr.shape)

        return {
            "mask_path": str(mask_path),
            "flow_path": flow_path,
            "mask_shape": tuple(mask_arr.shape),
            "flow_shape": flow_shape,
            "mask_dtype": mask_dtype_name,
            "flow_dtype": self.flow_dtype_name,
            "save_mode": self.save_mode,
        }
