"""LMDB-backed patch bundle for Ellipsoid_Layer_Continuation_IsoRadiusGrow.

Motivation
----------
The vanilla ``EllipsoidLayerContinuationPatchDataset`` reads one ``.npz`` file per
patch. Each Optuna trial and every epoch therefore does O(N_patches) small-file
reads against NFS, where the per-file latency dominates the total epoch time.

For hyper-parameter search on a *fixed* training subset (see
``fixed_train_subset_size`` in the optuna-target YAML), the same 4000 patches
are reused across every trial and every epoch. That workload is a perfect fit
for a single consolidated key/value store: build-once, read many times.

This module provides

* ``build_lmdb(...)`` + ``run_build_elc_iso_radius_grow_lmdb(...)`` – pack the
  fixed training subset (and optionally the full validation split) into a
  single LMDB bundle.
* ``LmdbEllipsoidLayerContinuationPatchDataset`` – drop-in replacement for the
  parquet/npz-backed dataset. Same ``__getitem__`` output shape and dtypes, so
  ``merge_samples_for_batch`` / ``collate_patch_samples`` / ``_run_epoch`` work
  unchanged.

Scope
-----
Only the optuna-target pipeline is wired to consume LMDB in this change set
(``elc_iso_radius_grow_optuna_target.optimize``). Regular ``train.py`` still
reads from the parquet index. Extend later if needed.
"""

from __future__ import annotations

import json
import pickle
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

try:  # pragma: no cover – availability depends on the conda env
    import lmdb  # type: ignore[import-not-found]

    _LMDB_IMPORT_ERROR: Optional[BaseException] = None
except Exception as _err:  # pragma: no cover
    lmdb = None  # type: ignore[assignment]
    _LMDB_IMPORT_ERROR = _err


LMDB_VERSION = 1
_META_KEY_INFO = b"__meta__/info"
_META_KEY_VERSION = b"__meta__/version"
_DEFAULT_MAP_SIZE = 8 * 1024 * 1024 * 1024  # 8 GiB; 4000 patches comfortably fit.


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LmdbBundlePaths:
    bundle_root: Path  # <run_root>/Ellipsoid_Layer_Continuation_IsoRadiusGrow/Lmdb/<bundle_name>/
    env_path: Path     # bundle_root / "db.lmdb"   (LMDB env, a directory)
    info_json: Path    # bundle_root / "info.json" (human-readable copy of meta)


def resolve_bundle_paths(run_root: Path, bundle_name: str) -> LmdbBundlePaths:
    base = (
        Path(run_root)
        / "Ellipsoid_Layer_Continuation_IsoRadiusGrow"
        / "Lmdb"
        / str(bundle_name)
    )
    base.mkdir(parents=True, exist_ok=True)
    return LmdbBundlePaths(
        bundle_root=base,
        env_path=base / "db.lmdb",
        info_json=base / "info.json",
    )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def _require_lmdb() -> None:
    if lmdb is None:
        raise RuntimeError(
            "The 'lmdb' Python package is not installed in the active environment. "
            "Install it into the `reconstruct` conda env, e.g.:\n"
            "    conda install -c conda-forge python-lmdb      # preferred\n"
            "    # or, if pip must be used:  pip install lmdb"
        ) from _LMDB_IMPORT_ERROR


def _patch_key(split: str, patch_id: str) -> bytes:
    return f"patch/{split}/{patch_id}".encode("utf-8")


def _sample_schema() -> Dict[str, Dict[str, Any]]:
    return {
        "patch_id": {"dtype": "str", "description": "patch identifier"},
        "xy": {"dtype": "float32", "description": "(N, 2) node 2D coordinates"},
        "rho2d": {"dtype": "float32", "description": "(N, D) radial profile per node"},
        "edge_src": {"dtype": "int64", "description": "(E,) edge source indices"},
        "edge_dst": {"dtype": "int64", "description": "(E,) edge destination indices"},
        "edge_feat": {"dtype": "float32", "description": "(E, 3) edge features"},
        "mask_area": {"dtype": "float32", "description": "(N,) per-node mask area"},
    }


def _load_patch_from_npz(path: Path) -> Dict[str, Any]:
    """Load one ``.npz`` with the exact dtypes used by the Torch Dataset."""
    x = np.load(path, allow_pickle=False)
    return {
        "patch_id": str(x["patch_id"]),
        "xy": np.ascontiguousarray(x["xy"], dtype=np.float32),
        "rho2d": np.ascontiguousarray(x["rho2d"], dtype=np.float32),
        "edge_src": np.ascontiguousarray(x["edge_src"], dtype=np.int64),
        "edge_dst": np.ascontiguousarray(x["edge_dst"], dtype=np.int64),
        "edge_feat": np.ascontiguousarray(x["edge_feat"], dtype=np.float32),
        "mask_area": np.ascontiguousarray(x["mask_area"], dtype=np.float32),
    }


def _serialize(sample: Dict[str, Any]) -> bytes:
    # Pickle protocol 5 is efficient for numpy arrays; LMDB values are trusted
    # because we only ever load what we ourselves produced with ``build_lmdb``.
    return pickle.dumps(sample, protocol=pickle.HIGHEST_PROTOCOL)


def _deserialize(blob: bytes) -> Dict[str, Any]:
    return pickle.loads(blob)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build_lmdb(
    *,
    source_data_dir: Path,
    train_index_df: pd.DataFrame,
    val_index_df: Optional[pd.DataFrame],
    out_paths: LmdbBundlePaths,
    bundle_name: str,
    subset_size: int,
    subset_seed: int,
    map_size: int = _DEFAULT_MAP_SIZE,
    logger: Any = None,
) -> Dict[str, Any]:
    """Pack ``train`` (subset) and (optional) ``val`` into one LMDB env.

    The training subset is selected deterministically:
    ``rng = np.random.default_rng(subset_seed); order = rng.permutation(n)[:subset_size]``.
    This matches the fixed-subset logic in ``optimize.py``, so users can choose
    the same ``subset_seed`` and be sure the LMDB holds exactly the subset that
    the Optuna search would otherwise have sliced every trial.
    """
    _require_lmdb()

    n_train_full = int(len(train_index_df))
    if 0 < int(subset_size) < n_train_full:
        rng = np.random.default_rng(int(subset_seed) & 0xFFFFFFFF)
        order = rng.permutation(n_train_full)[: int(subset_size)].tolist()
        train_subset = train_index_df.iloc[order].reset_index(drop=True)
        effective_subset_size = int(subset_size)
    else:
        train_subset = train_index_df.reset_index(drop=True)
        effective_subset_size = n_train_full

    val_subset = val_index_df.reset_index(drop=True) if val_index_df is not None else None

    # One-shot build: remove any previous env at this path.
    if out_paths.env_path.exists() or out_paths.env_path.is_symlink():
        if out_paths.env_path.is_dir() and not out_paths.env_path.is_symlink():
            shutil.rmtree(out_paths.env_path)
        else:
            out_paths.env_path.unlink()

    env = lmdb.open(
        str(out_paths.env_path),
        map_size=int(map_size),
        subdir=True,
        readonly=False,
        lock=True,
        readahead=False,
        meminit=False,
        max_readers=256,
        sync=False,
        writemap=False,
    )

    t0 = time.perf_counter()
    train_keys: List[str] = []
    val_keys: List[str] = []

    try:
        with env.begin(write=True) as txn:
            for i in range(len(train_subset)):
                row = train_subset.iloc[i]
                sample = _load_patch_from_npz(Path(str(row["sample_path"])))
                pid = sample["patch_id"]
                txn.put(_patch_key("train", pid), _serialize(sample))
                train_keys.append(pid)
                if logger is not None and (i + 1) % 200 == 0:
                    logger.info("build-lmdb train %d/%d", i + 1, len(train_subset))

            if val_subset is not None:
                for i in range(len(val_subset)):
                    row = val_subset.iloc[i]
                    sample = _load_patch_from_npz(Path(str(row["sample_path"])))
                    pid = sample["patch_id"]
                    txn.put(_patch_key("val", pid), _serialize(sample))
                    val_keys.append(pid)
                    if logger is not None and (i + 1) % 200 == 0:
                        logger.info("build-lmdb val %d/%d", i + 1, len(val_subset))

            info: Dict[str, Any] = {
                "version": LMDB_VERSION,
                "bundle_name": bundle_name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source_data_dir": str(source_data_dir),
                "subset_size": int(effective_subset_size),
                "subset_seed": int(subset_seed),
                "n_train": int(len(train_keys)),
                "n_val": int(len(val_keys)),
                "splits": {
                    "train": {"size": int(len(train_keys)), "keys": list(train_keys)},
                    "val": {"size": int(len(val_keys)), "keys": list(val_keys)},
                },
                "schema": _sample_schema(),
            }
            txn.put(_META_KEY_VERSION, str(LMDB_VERSION).encode("utf-8"))
            txn.put(_META_KEY_INFO, json.dumps(info, ensure_ascii=False).encode("utf-8"))

        env.sync()
    finally:
        env.close()

    # Human-friendly copy of info (without the long key lists).
    out_paths.info_json.write_text(
        json.dumps(
            {k: v for k, v in info.items() if k != "splits"},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    elapsed = round(time.perf_counter() - t0, 3)
    if logger is not None:
        logger.info(
            "build-lmdb done bundle=%s train=%d val=%d elapsed_s=%s env=%s",
            bundle_name,
            len(train_keys),
            len(val_keys),
            elapsed,
            str(out_paths.env_path),
        )

    return {
        "bundle_name": bundle_name,
        "env_path": str(out_paths.env_path),
        "info_json": str(out_paths.info_json),
        "n_train": int(len(train_keys)),
        "n_val": int(len(val_keys)),
        "subset_size": int(effective_subset_size),
        "subset_seed": int(subset_seed),
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class LmdbEllipsoidLayerContinuationPatchDataset(Dataset):
    """Drop-in replacement for ``EllipsoidLayerContinuationPatchDataset`` using LMDB.

    The output of ``__getitem__`` is byte-for-byte identical to the original
    parquet/npz dataset (same keys, numpy arrays, dtypes), so the existing
    ``merge_samples_for_batch`` / ``collate_patch_samples`` pipeline is reused
    without modification.

    The LMDB ``env`` handle is opened **lazily** on first ``__getitem__`` so
    that DataLoader worker processes (forked via ``num_workers > 0``) each get
    their own env. The handle is also scrubbed on pickling for the same reason.
    """

    def __init__(self, *, env_path: Path, split: str) -> None:
        _require_lmdb()
        self._env_path = str(env_path)
        self._split = str(split)
        self._env: Any = None  # opened lazily per-process

        # Read the key list once in the parent process – it's tiny metadata.
        env = lmdb.open(
            self._env_path,
            readonly=True,
            lock=False,
            readahead=False,
            subdir=True,
            max_readers=256,
        )
        try:
            with env.begin(write=False) as txn:
                raw = txn.get(_META_KEY_INFO)
                if raw is None:
                    raise RuntimeError(f"LMDB env missing meta info: {self._env_path}")
                info = json.loads(raw.decode("utf-8"))
        finally:
            env.close()

        splits_info = info.get("splits", {})
        if self._split not in splits_info:
            raise KeyError(
                f"split '{self._split}' not present in LMDB bundle {self._env_path}; "
                f"available splits: {sorted(splits_info.keys())}"
            )
        self._keys: List[str] = list(splits_info[self._split]["keys"])
        self._info: Dict[str, Any] = {k: v for k, v in info.items() if k != "splits"}

    @property
    def info(self) -> Dict[str, Any]:
        return self._info

    @property
    def env_path(self) -> str:
        return self._env_path

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._keys)

    def _ensure_env(self) -> Any:
        if self._env is None:
            self._env = lmdb.open(
                self._env_path,
                readonly=True,
                lock=False,
                readahead=False,
                subdir=True,
                max_readers=256,
                meminit=False,
            )
        return self._env

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        key = _patch_key(self._split, self._keys[int(idx)])
        env = self._ensure_env()
        with env.begin(write=False, buffers=False) as txn:
            blob = txn.get(key)
        if blob is None:
            raise KeyError(f"missing LMDB key: {key!r} in {self._env_path}")
        return _deserialize(bytes(blob))

    def __getstate__(self) -> Dict[str, Any]:
        # DataLoader workers will be forked with this instance; drop the env
        # handle so each worker opens its own lazy copy.
        state = dict(self.__dict__)
        state["_env"] = None
        return state


# ---------------------------------------------------------------------------
# High-level runner (called from CLI)
# ---------------------------------------------------------------------------


def run_build_elc_iso_radius_grow_lmdb(
    *,
    cfg: Dict[str, Any],
    run_id: str,
    logger: Any,
    bundle_name: str,
    subset_size: int,
    subset_seed: int,
    include_val: bool = True,
) -> Dict[str, Any]:
    """Resolve paths from config, read parquet indices, and hand off to ``build_lmdb``."""
    from .io import ensure_elc_iso_radius_grow_dirs, resolve_run_root
    from .train import select_split_indices

    run_root = resolve_run_root(cfg, run_id)
    dirs = ensure_elc_iso_radius_grow_dirs(run_root)
    split_df = select_split_indices(dirs, stage="full")

    source_data_dir = dirs.data
    out_paths = resolve_bundle_paths(run_root, bundle_name=bundle_name)

    logger.info(
        "build-lmdb start run_id=%s bundle=%s subset_size=%d subset_seed=%d include_val=%s env=%s",
        run_id,
        bundle_name,
        int(subset_size),
        int(subset_seed),
        bool(include_val),
        str(out_paths.env_path),
    )
    return build_lmdb(
        source_data_dir=source_data_dir,
        train_index_df=split_df["train"],
        val_index_df=split_df["val"] if include_val else None,
        out_paths=out_paths,
        bundle_name=bundle_name,
        subset_size=int(subset_size),
        subset_seed=int(subset_seed),
        logger=logger,
    )


__all__ = [
    "LMDB_VERSION",
    "LmdbBundlePaths",
    "LmdbEllipsoidLayerContinuationPatchDataset",
    "build_lmdb",
    "resolve_bundle_paths",
    "run_build_elc_iso_radius_grow_lmdb",
]
