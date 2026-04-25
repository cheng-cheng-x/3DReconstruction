#!/usr/bin/env bash
# 单机单任务：在**已登录的节点**上跑一个 shard（占一张 GPU）。
# 用法：
#   export CUDA_VISIBLE_DEVICES=0   # 由调用方设定
#   bash bracs_cellpose_tile_shard.sh <shard_idx> <num_shards> [run_id]
#
# 日志：${BRACS_CELLPOSE_OUT}/logs/nohup_cellpose_shard{idx}_of{n}_{run_id}.log
set -euo pipefail

SHARD_IDX="${1:?shard_idx}"
NUM_SHARDS="${2:?num_shards}"
RUN_ID="${3:-$(date +%Y%m%d_%H%M%S)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=bracs_cellpose_env.inc.sh
source "${SCRIPT_DIR}/bracs_cellpose_env.inc.sh"

: "${CUDA_VISIBLE_DEVICES:?请设置 CUDA_VISIBLE_DEVICES（单卡独占）}"

cd "${BRACS_PROJECT_ROOT}"
mkdir -p "${BRACS_CELLPOSE_OUT}/logs"

LOG_FILE="${BRACS_CELLPOSE_OUT}/logs/nohup_cellpose_shard${SHARD_IDX}of${NUM_SHARDS}_${RUN_ID}.log"

echo "[run] shard ${SHARD_IDX}/${NUM_SHARDS} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[run] log -> ${LOG_FILE}"

nohup "${BRACS_PYTHON}" -m Code.BRACS.roi_preprocess.cli cellpose_tiles \
  -c "${BRACS_CELLPOSE_CFG}" \
  --shard-idx "${SHARD_IDX}" \
  --num-shards "${NUM_SHARDS}" \
  >> "${LOG_FILE}" 2>&1 &

echo "PID:$!"
echo "[run] tail: tail -f ${LOG_FILE}"
