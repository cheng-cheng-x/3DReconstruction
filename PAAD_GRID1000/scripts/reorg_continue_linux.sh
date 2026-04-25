#!/usr/bin/env bash
set -euo pipefail

ROOTS=(
  "/export/home/bs2021/haocheng/Data/3DReconstruction/Raw_Data/PAAD_GRID1000/PAAD_11Z_L0_GRID1000_NOOVERLAP"
  "/export/home/bs2021/haocheng/Data/3DReconstruction/Raw_Data/PAAD_GRID1000/PAAD_DX1_L0_GRID1000_NOOVERLAP"
)

log() {
  echo "[$(date '+%F %T')] $*"
}

for ROOT in "${ROOTS[@]}"; do
  IMG_DIR="$ROOT/images"
  META_DIR="$ROOT/meta"
  MANIFEST="$META_DIR/patch_manifest.csv"

  log "START root=$ROOT"
  if [[ ! -d "$IMG_DIR" ]]; then
    log "SKIP missing images dir: $IMG_DIR"
    continue
  fi
  if [[ ! -f "$MANIFEST" ]]; then
    log "SKIP missing manifest: $MANIFEST"
    continue
  fi

  TOP_FILES_BEFORE=$(find "$IMG_DIR" -mindepth 1 -maxdepth 1 -type f | wc -l)
  TOP_DIRS_BEFORE=$(find "$IMG_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l)
  log "BEFORE top_files=$TOP_FILES_BEFORE top_dirs=$TOP_DIRS_BEFORE"

  # Move root-level png files into per-slide subfolders by filename stem prefix before __x
  MOVED=0
  while IFS= read -r -d '' F; do
    BN="$(basename "$F")"
    STEM="${BN%%__x*}"
    DEST_DIR="$IMG_DIR/$STEM"
    mkdir -p "$DEST_DIR"
    mv "$F" "$DEST_DIR/$BN"
    MOVED=$((MOVED + 1))
    if (( MOVED % 50000 == 0 )); then
      log "MOVE_PROGRESS moved=$MOVED root=$ROOT"
    fi
  done < <(find "$IMG_DIR" -mindepth 1 -maxdepth 1 -type f -name '*.png' -print0)

  log "MOVE_DONE moved=$MOVED root=$ROOT"

  TS=$(date +%Y%m%d_%H%M%S)
  BAK="$META_DIR/patch_manifest.before_linux_reorg_${TS}.csv"
  cp -f "$MANIFEST" "$BAK"

  TMP="$MANIFEST.tmp"
  # CSV is simple (no embedded commas in these fields). Rebuild image_path as:
  # <root>/images/<source_image_without_.svs>/<patch_id>.png
  awk -F',' -v OFS=',' -v IMG_DIR="$IMG_DIR" '
    NR==1 { print; next }
    {
      src=$3
      sub(/\.svs$/, "", src)
      $4 = IMG_DIR "/" src "/" $1 ".png"
      print
    }
  ' "$MANIFEST" > "$TMP"
  mv -f "$TMP" "$MANIFEST"

  TOP_FILES_AFTER=$(find "$IMG_DIR" -mindepth 1 -maxdepth 1 -type f | wc -l)
  TOP_DIRS_AFTER=$(find "$IMG_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l)

  log "AFTER top_files=$TOP_FILES_AFTER top_dirs=$TOP_DIRS_AFTER"
  log "MANIFEST_UPDATED backup=$BAK"
  log "DONE root=$ROOT"
  echo "---"
done
