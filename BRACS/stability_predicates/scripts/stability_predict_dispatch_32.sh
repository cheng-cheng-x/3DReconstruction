#!/usr/bin/env bash
set -euo pipefail

# Dispatch predict_windows across 32_lulab GPUs (exclusive mode).
#
# Usage:
#   bash stability_predict_dispatch_32.sh <config_yaml>
#
# Mapping:
#   shard0 -> 32_lulab gpu0
#   shard1 -> 32_lulab gpu1

CFG="${1:?config yaml required}"

HOST="32_lulab"
NUM_SHARDS=2
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="/export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/stability_predicates/scripts"

RUN_ID="predw_$(date +%Y%m%d_%H%M%S)"
echo "[dispatch] host=${HOST} run_id=${RUN_ID} cfg=${CFG}"

ssh "${HOST}" "bash -lc '
  set -euo pipefail
  source \"${SCRIPT_DIR}/stability_env.inc.sh\"
  bash \"${SCRIPT_DIR}/stability_preflight.sh\" \"${CFG}\"
'"

ssh "${HOST}" "bash -lc '
  set -euo pipefail
  cd \"/export/home/bs2021/haocheng/3DReconstruction\"
  bash \"${SCRIPT_DIR}/stability_predict_shard.sh\" \"${CFG}\" 0 ${NUM_SHARDS} 0 \"${RUN_ID}\"
  bash \"${SCRIPT_DIR}/stability_predict_shard.sh\" \"${CFG}\" 1 ${NUM_SHARDS} 1 \"${RUN_ID}\"
  sleep 2
  nvidia-smi || true
'"

echo "[dispatch] started. logs under Result/BRACS/_stability_cellpose_logs/predict_windows/${RUN_ID}/ on ${HOST}"

