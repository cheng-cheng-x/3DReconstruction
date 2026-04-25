#!/usr/bin/env bash
# 单机单分片：mask -> .npz（CPU 为主，不占用 GPU）
# 用法: bash bracs_build_graph_tile_shard.sh <shard_idx> <num_shards> <run_id>
# 日志: <out_root>/logs/build_graph_tiles/<run_id>/{nohup_shard*of*.log, shard*of*.log(来自 Python)}
set -euo pipefail
SHARD_IDX="${1:?shard_idx}"
NUM_SHARDS="${2:?num_shards}"
RUN_ID="${3:?run_id (用于日志/ meta 子目录, 与 --log-run-id 一致)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=bracs_cellpose_env.inc.sh
source "${SCRIPT_DIR}/bracs_cellpose_env.inc.sh"
export BRACS_BUILD_GRAPH_LOG_RUN_ID="${RUN_ID}"
CFG="${BRACS_PROJECT_ROOT}/Code/BRACS/roi_preprocess/configs/bracs_roi_graph_tiles_v1.yaml"
LOG_DIR="${BRACS_CELLPOSE_OUT}/logs/build_graph_tiles/${RUN_ID}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/nohup_shard${SHARD_IDX}of${NUM_SHARDS}.log"
cd "${BRACS_PROJECT_ROOT}"
nohup "${BRACS_PYTHON}" -m Code.BRACS.roi_preprocess.cli build_graph_tiles \
  -c "${CFG}" --shard-idx "${SHARD_IDX}" --num-shards "${NUM_SHARDS}" --log-run-id "${RUN_ID}" \
  >> "${LOG_FILE}" 2>&1 &
echo "PID:$!"
echo "LOG_NOHUP:${LOG_FILE}"
echo "LOG_PY:${LOG_DIR}/shard${SHARD_IDX}of${NUM_SHARDS}.log"
