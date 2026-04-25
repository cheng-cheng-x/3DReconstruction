#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/export/home/bs2021/haocheng/3DReconstruction"
CONDA_SH="/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh"
ENV_NAME="reconstruct"

cd "$REPO_ROOT"
source "$CONDA_SH"
conda activate "$ENV_NAME"

ARCHIVE_ROOT="Result/Neural3DRecon_v2/_Archive"
mkdir -p "$ARCHIVE_ROOT"/{nohup,pid,logs}

RUN_TAG="multi4_v2_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$ARCHIVE_ROOT/logs/$RUN_TAG"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/master.log"
RUN_MAP="$LOG_DIR/segment_run_ids.csv"

echo "cancer,run_id" > "$RUN_MAP"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$MASTER_LOG"
}

run_step() {
  local step_name="$1"
  shift
  log "START $step_name"
  "$@" 2>&1 | tee "$LOG_DIR/${step_name}.log"
  log "DONE  $step_name"
}

log "RUN_TAG=$RUN_TAG"
log "Stage 1/3: patchify all cancers"

for C in brca lusc kich lgg; do
  CFG="Code/Neural3DRecon_v2/configs/v2/${C}.yaml"
  run_step "01_patchify_${C}" python Code/Neural3DRecon_v2/main.py patchify-svs --config "$CFG"
done

log "Stage 2/3: segment all cancers (serial for GPU safety)"
for C in brca lusc kich lgg; do
  CFG="Code/Neural3DRecon_v2/configs/v2/${C}.yaml"
  RUN_ID="${C}_svsall_cpsam_seg_v2_${RUN_TAG}"
  echo "${C^^},$RUN_ID" >> "$RUN_MAP"
  run_step "02_segment_${C}" python Code/Neural3DRecon_v2/main.py segment-nuclei --config "$CFG" --run-id "$RUN_ID"
done

log "Stage 3/3: merge + summarize"
run_step "03_merge_manifest" python Code/Neural3DRecon_v2/main.py merge-manifest --config Code/Neural3DRecon_v2/configs/v2/multi4.yaml
run_step "04_summarize_seg" python Code/Neural3DRecon_v2/main.py summarize-seg --config Code/Neural3DRecon_v2/configs/v2/multi4.yaml

log "ALL DONE multi4 to segmentation complete"
