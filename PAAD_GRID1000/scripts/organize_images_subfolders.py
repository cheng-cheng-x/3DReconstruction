#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path


def organize_one(root: Path) -> None:
    images_dir = root / "images"
    meta_dir = root / "meta"
    manifest = meta_dir / "patch_manifest.csv"

    if not images_dir.exists():
        raise FileNotFoundError(f"images dir not found: {images_dir}")
    if not manifest.exists():
        raise FileNotFoundError(f"manifest not found: {manifest}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = manifest.with_name(f"patch_manifest.before_subfolders_{ts}.csv")
    shutil.copy2(manifest, backup)

    tmp = manifest.with_suffix(".csv.tmp")

    moved = 0
    already = 0
    missing = 0
    rows = 0

    with manifest.open("r", encoding="utf-8", newline="") as fin, tmp.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise RuntimeError(f"manifest has no header: {manifest}")
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            rows += 1
            source_image = row.get("source_image", "")
            source_stem = Path(source_image).stem if source_image else "UNKNOWN"
            old_path = Path(row.get("image_path", ""))
            filename = old_path.name

            if not filename:
                writer.writerow(row)
                continue

            new_dir = images_dir / source_stem
            new_path = new_dir / filename
            new_dir.mkdir(parents=True, exist_ok=True)

            # Resolve the old file from manifest path first; fallback to flat images dir.
            old_candidate = old_path
            if not old_candidate.exists():
                fallback = images_dir / filename
                if fallback.exists():
                    old_candidate = fallback

            if new_path.exists():
                already += 1
            elif old_candidate.exists():
                shutil.move(str(old_candidate), str(new_path))
                moved += 1
            else:
                missing += 1

            row["image_path"] = str(new_path)
            writer.writerow(row)

    tmp.replace(manifest)

    print(f"[done] root={root}")
    print(f"[done] backup={backup}")
    print(f"[done] rows={rows} moved={moved} already={already} missing={missing}")


def main() -> None:
    p = argparse.ArgumentParser("Organize patch images into subfolders and update manifest image_path")
    p.add_argument("--root", action="append", required=True, help="Dataset root containing images/ and meta/patch_manifest.csv")
    args = p.parse_args()

    for r in args.root:
        organize_one(Path(r))


if __name__ == "__main__":
    main()
