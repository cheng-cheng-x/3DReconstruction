#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/stability_env.inc.sh"

CFG="${1:-}"
SHARD_IDX="${2:-}"
NUM_SHARDS="${3:-}"
GPU_ID="${4:-0}"

if [[ -z "${CFG}" || -z "${SHARD_IDX}" || -z "${NUM_SHARDS}" ]]; then
  echo "Usage: $0 CONFIG SHARD_IDX NUM_SHARDS [GPU_ID]" >&2
  exit 2
fi

cd "${PROJ_ROOT}"

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${PROJ_ROOT}/Result/BRACS/_stability_cellpose_logs"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

LOG_FILE="${LOG_DIR}/cellpose_${RUN_TAG}_shard${SHARD_IDX}of${NUM_SHARDS}_gpu${GPU_ID}.log"
echo "[launch] cfg=${CFG} shard=${SHARD_IDX}/${NUM_SHARDS} gpu=${GPU_ID} log=${LOG_FILE}"

nohup bash -lc "
  set -euo pipefail
  cd \"${PROJ_ROOT}\"
  \"${PY_BIN}\" -m Code.BRACS.stability_predicates.cli cellpose_windows -c \"${CFG}\" --shard-idx \"${SHARD_IDX}\" --num-shards \"${NUM_SHARDS}\"
" >\"${LOG_FILE}\" 2>&1 &

echo "PID:$!"
echo "${LOG_FILE}"

