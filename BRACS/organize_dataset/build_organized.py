"""Build the BRACS organized_dataset_v1 symlink tree.

WSI side:
  - Official test is preserved (symlink as-is).
  - Official val is DISCARDED (incomplete: missing Group_MT, Type_UDH); recorded only.
  - Official train is stratified-resampled by (Group, Type): ceil(val_ratio * n) per
    (Group, Type) go into new val (with a floor of ``min_val_per_type``), the rest
    into new train.

RoI side (driven by WSI new split, NOT by official RoI split):
  - Parent WSI id is parsed from RoI filename via ``wsi_id_regex``.
  - parent WSI in new {train, val, test}   -> symlink to corresponding new RoI split
  - parent WSI in official WSI val         -> record to roi_discarded_from_wsi_val.csv
  - parent WSI not found in local WSI tree -> record to roi_orphan.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image


LOGGER = logging.getLogger("bracs.organize_dataset")


@dataclass
class WsiEntry:
    wsi_id: str
    split_orig: str        # train / val / test (official)
    group: str             # Group_AT / Group_BT / Group_MT
    type_dir: str          # Type_N / Type_PB / ...
    type_name: str         # N / PB / UDH / ...
    src_path: Path

    @property
    def label7(self) -> Optional[int]:
        return None


@dataclass
class Config:
    raw: Dict[str, Any]

    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 42))

    @property
    def wsi_root(self) -> Path:
        return Path(self.raw["source"]["wsi_root"]).resolve()

    @property
    def roi_root(self) -> Path:
        return Path(self.raw["source"]["roi_root"]).resolve()

    @property
    def output_root(self) -> Path:
        return Path(self.raw["output_root"]).resolve()

    @property
    def val_ratio(self) -> float:
        return float(self.raw["wsi"].get("val_ratio", 0.15))

    @property
    def min_val_per_type(self) -> int:
        return int(self.raw["wsi"].get("min_val_per_type", 2))

    @property
    def wsi_exts(self) -> Tuple[str, ...]:
        return tuple(self.raw["wsi"].get("extensions", [".svs"]))

    @property
    def roi_exts(self) -> Tuple[str, ...]:
        return tuple(self.raw["roi"].get("extensions", [".png"]))

    @property
    def read_image_size(self) -> bool:
        return bool(self.raw["roi"].get("read_image_size", True))

    @property
    def wsi_id_regex(self) -> re.Pattern:
        pat = self.raw["roi"].get("wsi_id_regex", r"^(BRACS_[^_]+)_")
        return re.compile(pat)

    @property
    def label7(self) -> Dict[str, int]:
        return {k: int(v) for k, v in self.raw["label7"].items()}

    @property
    def label3(self) -> Dict[str, str]:
        return {k: str(v) for k, v in self.raw["label3"].items()}


def _setup_logger(out_root: Path) -> logging.Logger:
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    if not LOGGER.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        LOGGER.addHandler(sh)
        fh = logging.FileHandler(logs_dir / "organize_dataset.log", mode="a")
        fh.setFormatter(fmt)
        LOGGER.addHandler(fh)
    return LOGGER


def _scan_wsi(cfg: Config) -> List[WsiEntry]:
    entries: List[WsiEntry] = []
    exts = tuple(e.lower() for e in cfg.wsi_exts)
    for sp_dir in sorted((cfg.wsi_root).iterdir()):
        if not sp_dir.is_dir():
            continue
        sp = sp_dir.name
        if sp not in {"train", "val", "test"}:
            continue
        for grp_dir in sorted(sp_dir.iterdir()):
            if not grp_dir.is_dir() or not grp_dir.name.startswith("Group_"):
                continue
            for typ_dir in sorted(grp_dir.iterdir()):
                if not typ_dir.is_dir() or not typ_dir.name.startswith("Type_"):
                    continue
                typ_name = typ_dir.name[len("Type_") :]
                for f in sorted(typ_dir.iterdir()):
                    if not f.is_file():
                        continue
                    if f.suffix.lower() not in exts:
                        continue
                    entries.append(
                        WsiEntry(
                            wsi_id=f.stem,
                            split_orig=sp,
                            group=grp_dir.name,
                            type_dir=typ_dir.name,
                            type_name=typ_name,
                            src_path=f.resolve(),
                        )
                    )
    LOGGER.info("scanned %d WSI entries under %s", len(entries), cfg.wsi_root)
    return entries


def _stratified_resplit(
    train_entries: List[WsiEntry], *, val_ratio: float, min_val_per_type: int, seed: int
) -> Dict[str, str]:
    """Return {wsi_id -> new_split in {train,val}} for official train entries."""
    buckets: Dict[Tuple[str, str], List[WsiEntry]] = {}
    for e in train_entries:
        buckets.setdefault((e.group, e.type_name), []).append(e)

    rng = np.random.default_rng(seed)
    mapping: Dict[str, str] = {}
    for key, items in sorted(buckets.items()):
        n = len(items)
        n_val = max(min_val_per_type, int(math.ceil(val_ratio * n)))
        n_val = min(n_val, max(0, n - 1))  # leave at least 1 for train if possible
        idx = rng.permutation(n)
        val_idx = set(idx[:n_val].tolist())
        for i, e in enumerate(sorted(items, key=lambda x: x.wsi_id)):
            mapping[e.wsi_id] = "val" if i in val_idx else "train"
        LOGGER.info(
            "stratified split %s/%s: total=%d new_val=%d new_train=%d",
            key[0], key[1], n, n_val, n - n_val,
        )
    return mapping


def _build_wsi_plan(cfg: Config, entries: List[WsiEntry]) -> Dict[str, Dict[str, Any]]:
    """Return {wsi_id -> plan} where plan has keys:
        wsi_id, split_orig, split_new (or None if discarded), group, type_name,
        label_7, label_3, src_path.
    Official val entries get split_new=None (discarded).
    """
    official_train = [e for e in entries if e.split_orig == "train"]
    official_val = [e for e in entries if e.split_orig == "val"]
    official_test = [e for e in entries if e.split_orig == "test"]

    new_split = _stratified_resplit(
        official_train,
        val_ratio=cfg.val_ratio,
        min_val_per_type=cfg.min_val_per_type,
        seed=cfg.seed,
    )

    l7 = cfg.label7
    l3 = cfg.label3
    plan: Dict[str, Dict[str, Any]] = {}
    for e in official_train:
        plan[e.wsi_id] = {
            "wsi_id": e.wsi_id,
            "split_orig": e.split_orig,
            "split_new": new_split[e.wsi_id],
            "group": e.group,
            "type_name": e.type_name,
            "label_7": l7.get(e.type_name),
            "label_3": l3.get(e.type_name),
            "src_path": str(e.src_path),
        }
    for e in official_val:
        plan[e.wsi_id] = {
            "wsi_id": e.wsi_id,
            "split_orig": e.split_orig,
            "split_new": None,   # discarded
            "group": e.group,
            "type_name": e.type_name,
            "label_7": l7.get(e.type_name),
            "label_3": l3.get(e.type_name),
            "src_path": str(e.src_path),
        }
    for e in official_test:
        plan[e.wsi_id] = {
            "wsi_id": e.wsi_id,
            "split_orig": e.split_orig,
            "split_new": "test",
            "group": e.group,
            "type_name": e.type_name,
            "label_7": l7.get(e.type_name),
            "label_3": l3.get(e.type_name),
            "src_path": str(e.src_path),
        }
    return plan


def _safe_symlink(src: Path, dst: Path) -> str:
    """Create a symlink dst -> src (absolute). Return one of
    {created, exists_ok, exists_mismatch}.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        try:
            cur = os.readlink(dst)
        except OSError:
            return "exists_mismatch"
        if cur == str(src):
            return "exists_ok"
        return "exists_mismatch"
    os.symlink(str(src), str(dst))
    return "created"


def _materialize_wsi_symlinks(cfg: Config, plan: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    stats = {"created": 0, "exists_ok": 0, "exists_mismatch": 0, "discarded": 0}
    out_wsi = cfg.output_root / "WSI"
    for wid, info in plan.items():
        if info["split_new"] is None:
            stats["discarded"] += 1
            continue
        dst = (
            out_wsi
            / info["split_new"]
            / info["group"]
            / f"Type_{info['type_name']}"
            / f"{wid}.svs"
        )
        status = _safe_symlink(Path(info["src_path"]), dst)
        stats[status] += 1
        info["link_path"] = str(dst)
    LOGGER.info("WSI symlink done: %s", stats)
    return stats


def _image_size(path: Path) -> Tuple[Optional[int], Optional[int]]:
    try:
        with Image.open(path) as im:
            w, h = im.size
            return int(w), int(h)
    except Exception:
        return None, None


def _scan_roi_and_route(cfg: Config, wsi_plan: Dict[str, Dict[str, Any]]):
    rx = cfg.wsi_id_regex
    exts = tuple(e.lower() for e in cfg.roi_exts)
    l7 = cfg.label7
    l3 = cfg.label3

    routed: List[Dict[str, Any]] = []
    discarded_from_val: List[Dict[str, Any]] = []
    orphans: List[Dict[str, Any]] = []

    for sp_dir in sorted((cfg.roi_root).iterdir()):
        if not sp_dir.is_dir():
            continue
        sp_orig = sp_dir.name
        if sp_orig not in {"train", "val", "test"}:
            continue
        for cls_dir in sorted(sp_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls_folder = cls_dir.name  # e.g. '0_N'
            try:
                label_num_str, cls_name = cls_folder.split("_", 1)
            except ValueError:
                continue
            label_num = int(label_num_str)
            label_3 = l3.get(cls_name)
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in exts:
                    continue
                m = rx.match(f.name)
                wsi_id = m.group(1) if m else None
                entry_base = {
                    "roi_id": f.stem,
                    "file_name": f.name,
                    "split_orig": sp_orig,
                    "class_dir": cls_folder,
                    "type_name": cls_name,
                    "label_7": label_num,
                    "label_3": label_3,
                    "wsi_id": wsi_id,
                    "src_path": str(f.resolve()),
                }
                if cfg.read_image_size:
                    w, h = _image_size(f)
                    entry_base["width"] = w
                    entry_base["height"] = h
                if wsi_id is None or wsi_id not in wsi_plan:
                    orphans.append(entry_base)
                    continue
                wsi_info = wsi_plan[wsi_id]
                new_sp = wsi_info["split_new"]
                if new_sp is None:
                    discarded_from_val.append({**entry_base, "wsi_split_orig": wsi_info["split_orig"]})
                    continue
                routed.append({**entry_base, "split_new": new_sp, "wsi_split_orig": wsi_info["split_orig"]})
    LOGGER.info(
        "scanned RoI: routed=%d discarded_from_wsi_val=%d orphan=%d",
        len(routed), len(discarded_from_val), len(orphans),
    )
    return routed, discarded_from_val, orphans


def _materialize_roi_symlinks(cfg: Config, routed: List[Dict[str, Any]]) -> Dict[str, int]:
    stats = {"created": 0, "exists_ok": 0, "exists_mismatch": 0}
    out_roi = cfg.output_root / "RoI"
    for r in routed:
        dst = (
            out_roi
            / r["split_new"]
            / r["class_dir"]
            / r["file_name"]
        )
        status = _safe_symlink(Path(r["src_path"]), dst)
        stats[status] += 1
        r["link_path"] = str(dst)
    LOGGER.info("RoI symlink done: %s", stats)
    return stats


def _write_csv(rows: List[Dict[str, Any]], path: Path, columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fo:
        writer = csv.DictWriter(fo, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _summarise_wsi(plan: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "totals": {"n_wsi_total": len(plan)},
        "by_new_split": {},
        "by_orig_split": {},
        "discarded_official_val": [],
    }
    for info in plan.values():
        bs = info["split_orig"]
        summary["by_orig_split"][bs] = summary["by_orig_split"].get(bs, 0) + 1
        ns = info["split_new"]
        key = ns if ns is not None else "discarded_official_val"
        summary["by_new_split"][key] = summary["by_new_split"].get(key, 0) + 1

    by_split_type: Dict[str, Dict[str, Dict[str, int]]] = {}
    for info in plan.values():
        ns = info["split_new"] if info["split_new"] is not None else "discarded_official_val"
        grp = info["group"]
        typ = info["type_name"]
        by_split_type.setdefault(ns, {}).setdefault(grp, {}).setdefault(typ, 0)
        by_split_type[ns][grp][typ] += 1
    summary["by_new_split_group_type"] = by_split_type

    for info in plan.values():
        if info["split_orig"] == "val":
            summary["discarded_official_val"].append(
                {"wsi_id": info["wsi_id"], "group": info["group"], "type_name": info["type_name"]}
            )
    return summary


def _summarise_roi(routed: List[Dict[str, Any]], discarded: List[Dict[str, Any]], orphans: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "totals": {
            "n_routed": len(routed),
            "n_discarded_from_wsi_val": len(discarded),
            "n_orphan": len(orphans),
            "n_all_found": len(routed) + len(discarded) + len(orphans),
        },
        "by_new_split_class": {},
        "by_orig_split_class": {},
    }
    for r in routed:
        ns = r["split_new"]
        cd = r["class_dir"]
        summary["by_new_split_class"].setdefault(ns, {}).setdefault(cd, 0)
        summary["by_new_split_class"][ns][cd] += 1
    for r in routed + discarded + orphans:
        so = r["split_orig"]
        cd = r["class_dir"]
        summary["by_orig_split_class"].setdefault(so, {}).setdefault(cd, 0)
        summary["by_orig_split_class"][so][cd] += 1
    return summary


def run(cfg_path: Path) -> Dict[str, Any]:
    with cfg_path.open("r", encoding="utf-8") as fi:
        cfg = Config(raw=yaml.safe_load(fi))
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    _setup_logger(cfg.output_root)
    meta_dir = cfg.output_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("organize_dataset start; output_root=%s", cfg.output_root)

    # --- WSI ---
    entries = _scan_wsi(cfg)
    wsi_plan = _build_wsi_plan(cfg, entries)
    wsi_stats = _materialize_wsi_symlinks(cfg, wsi_plan)

    wsi_rows: List[Dict[str, Any]] = []
    for info in wsi_plan.values():
        wsi_rows.append(
            {
                "wsi_id": info["wsi_id"],
                "split_new": info["split_new"] if info["split_new"] is not None else "",
                "split_orig": info["split_orig"],
                "group": info["group"],
                "type_name": info["type_name"],
                "label_7": info["label_7"],
                "label_3": info["label_3"],
                "src_path": info["src_path"],
                "link_path": info.get("link_path", ""),
                "discarded_official_val": info["split_orig"] == "val",
            }
        )
    _write_csv(
        wsi_rows,
        meta_dir / "wsi_manifest.csv",
        [
            "wsi_id", "split_new", "split_orig", "group", "type_name",
            "label_7", "label_3", "src_path", "link_path", "discarded_official_val",
        ],
    )
    wsi_val_rows = [r for r in wsi_rows if r["split_orig"] == "val"]
    _write_csv(
        wsi_val_rows,
        meta_dir / "wsi_val_official_incomplete.csv",
        ["wsi_id", "split_orig", "group", "type_name", "label_7", "label_3", "src_path"],
    )
    (meta_dir / "wsi_split_summary.json").write_text(
        json.dumps(_summarise_wsi(wsi_plan), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # --- RoI ---
    routed, discarded, orphans = _scan_roi_and_route(cfg, wsi_plan)
    roi_stats = _materialize_roi_symlinks(cfg, routed)

    roi_manifest_cols = [
        "roi_id", "file_name", "split_new", "split_orig", "class_dir", "type_name",
        "label_7", "label_3", "wsi_id", "width", "height", "src_path", "link_path",
    ]
    _write_csv(routed, meta_dir / "roi_manifest.csv", roi_manifest_cols)
    _write_csv(
        discarded,
        meta_dir / "roi_discarded_from_wsi_val.csv",
        [
            "roi_id", "file_name", "split_orig", "class_dir", "type_name", "label_7",
            "label_3", "wsi_id", "wsi_split_orig", "width", "height", "src_path",
        ],
    )
    _write_csv(
        orphans,
        meta_dir / "roi_orphan.csv",
        [
            "roi_id", "file_name", "split_orig", "class_dir", "type_name", "label_7",
            "label_3", "wsi_id", "width", "height", "src_path",
        ],
    )
    (meta_dir / "roi_split_summary.json").write_text(
        json.dumps(_summarise_roi(routed, discarded, orphans), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Top-level summary
    full_summary = {
        "config_path": str(cfg_path.resolve()),
        "output_root": str(cfg.output_root),
        "wsi": {
            "symlink_stats": wsi_stats,
            "n_total": len(wsi_plan),
            "summary_file": "meta/wsi_split_summary.json",
        },
        "roi": {
            "symlink_stats": roi_stats,
            "n_routed": len(routed),
            "n_discarded_from_wsi_val": len(discarded),
            "n_orphan": len(orphans),
            "summary_file": "meta/roi_split_summary.json",
        },
    }
    (cfg.output_root / "build_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    LOGGER.info("organize_dataset done; summary=%s", full_summary)
    return full_summary


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Build BRACS organized_dataset_v1 (symlink tree)")
    p.add_argument(
        "--config", "-c", type=str, required=True,
        help="Path to bracs_organized_v1.yaml",
    )
    args = p.parse_args(argv)
    run(Path(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
