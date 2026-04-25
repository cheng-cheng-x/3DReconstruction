#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/stability_env.inc.sh"

CFG="${1:-}"
SHARD_IDX="${2:-}"
NUM_SHARDS="${3:-}"
GPU_ID="${4:-0}"
RUN_ID="${5:-}"

if [[ -z "${CFG}" || -z "${SHARD_IDX}" || -z "${NUM_SHARDS}" || -z "${RUN_ID}" ]]; then
  echo "Usage: $0 CONFIG SHARD_IDX NUM_SHARDS GPU_ID RUN_ID" >&2
  exit 2
fi

cd "${PROJ_ROOT}"

LOG_DIR="${PROJ_ROOT}/Result/BRACS/_stability_cellpose_logs/predict_windows/${RUN_ID}"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
LOG_FILE="${LOG_DIR}/shard${SHARD_IDX}of${NUM_SHARDS}_gpu${GPU_ID}.log"
echo "[launch] cfg=${CFG} shard=${SHARD_IDX}/${NUM_SHARDS} gpu=${GPU_ID} run_id=${RUN_ID} log=${LOG_FILE}"

nohup bash -lc "
  set -euo pipefail
  cd \"${PROJ_ROOT}\"
  \"${PY_BIN}\" -m Code.BRACS.stability_predicates.cli predict_windows -c \"${CFG}\" --shard-idx \"${SHARD_IDX}\" --num-shards \"${NUM_SHARDS}\" --log-run-id \"${RUN_ID}\"
" >"${LOG_FILE}" 2>&1 &

echo "PID:$!"
echo "${LOG_FILE}"

