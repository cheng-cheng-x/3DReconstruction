#!/usr/bin/env bash
# Single GPU shard runner for predict_tiles_raw.
#
# Usage:
#   export CUDA_VISIBLE_DEVICES=0
#   bash bracs_model_pred_tile_shard.sh <shard_idx> <num_shards> <run_id>
#
# Logs:
#   <out_root>/logs/model_pred_elc_irg/<run_id>/nohup_shard{idx}of{n}.log
set -euo pipefail

SHARD_IDX="${1:?shard_idx}"
NUM_SHARDS="${2:?num_shards}"
RUN_ID="${3:?run_id}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/bracs_model_pred_env.inc.sh"

: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES}"

cd "${BRACS_PROJECT_ROOT}"

LOG_DIR="/export/home/bs2021/haocheng/3DReconstruction/Result/BRACS/roi_preprocess_tiles1000_v1/logs/model_pred_elc_irg/${RUN_ID}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/nohup_shard${SHARD_IDX}of${NUM_SHARDS}.log"

nohup "${BRACS_PYTHON}" -m Code.BRACS.roi_preprocess.cli predict_tiles_raw \
  -c "${BRACS_PRED_CFG}" \
  --shard-idx "${SHARD_IDX}" \
  --num-shards "${NUM_SHARDS}" \
  --log-run-id "${RUN_ID}" \
  >> "${LOG_FILE}" 2>&1 &

echo "PID:$!"
echo "LOG:${LOG_FILE}"

