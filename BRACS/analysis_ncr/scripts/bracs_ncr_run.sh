#!/usr/bin/env bash
set -euo pipefail

# Run BRACS N:C analysis on a CPU node.
# Usage:
#   bash Code/BRACS/analysis_ncr/scripts/bracs_ncr_run.sh Code/BRACS/analysis_ncr/configs/ncr_v1.yaml

CFG="${1:-Code/BRACS/analysis_ncr/configs/ncr_v1.yaml}"
RUN_ID="${BRACS_NCR_RUN_ID:-ncr_$(date +%Y%m%d_%H%M%S)}"

ROOT="/home/cheeng/remote_Reconstruction"
LOG_DIR="${ROOT}/Result/BRACS/analysis_ncr_v1/logs"
mkdir -p "${LOG_DIR}"

echo "[bracs_ncr_run] run_id=${RUN_ID}"
echo "[bracs_ncr_run] cfg=${CFG}"

nohup python -m Code.BRACS.analysis_ncr.cli all \
  --config "${CFG}" \
  > "${LOG_DIR}/run_${RUN_ID}.out" 2>&1 &

echo "[bracs_ncr_run] started pid=$!"
echo "[bracs_ncr_run] tail -f ${LOG_DIR}/run_${RUN_ID}.out"

