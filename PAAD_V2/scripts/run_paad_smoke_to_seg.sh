#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/export/home/bs2021/haocheng/3DReconstruction"
CONDA_SH="/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh"
ENV_NAME="reconstruct"

cd "$REPO_ROOT"
source "$CONDA_SH"
conda activate "$ENV_NAME"

ARCHIVE_ROOT="Result/PAAD_V2/_Archive"
mkdir -p "$ARCHIVE_ROOT"/{nohup,pid,logs}

RUN_TAG="paad_smoke5_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$ARCHIVE_ROOT/logs/$RUN_TAG"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/master.log"

echo "[$(date '+%F %T')] RUN_TAG=$RUN_TAG" | tee -a "$MASTER_LOG"

echo "[$(date '+%F %T')] Stage 1/2: patchify smoke(5 slides)" | tee -a "$MASTER_LOG"
python Code/PAAD_V2/main.py patchify-svs --config Code/PAAD_V2/configs/v2/paad_smoke5.yaml \
  2>&1 | tee "$LOG_DIR/01_patchify_smoke5.log"

RUN_ID="paad_svsall_cpsam_seg_v2_${RUN_TAG}"
echo "[$(date '+%F %T')] Stage 2/2: segment smoke run_id=$RUN_ID" | tee -a "$MASTER_LOG"
python Code/PAAD_V2/main.py segment-nuclei --config Code/PAAD_V2/configs/v2/paad_smoke5.yaml --run-id "$RUN_ID" \
  2>&1 | tee "$LOG_DIR/02_segment_smoke5.log"

echo "run_id=$RUN_ID" | tee "$LOG_DIR/run_id.txt"
echo "[$(date '+%F %T')] DONE smoke to segmentation" | tee -a "$MASTER_LOG"
