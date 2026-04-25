#!/usr/bin/env bash
set -euo pipefail

# Launch build_graph_windows shards on 32_lulab.
#
# Usage:
#   bash stability_build_graph_dispatch_32.sh <config_yaml> <num_shards>
#
# It will create a run_id (timestamp) and start all shards via ssh+nohup.

CFG="${1:?config yaml required}"
NUM_SHARDS="${2:?num_shards required}"

HOST="32_lulab"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUN_ID="bgw_$(date +%Y%m%d_%H%M%S)"
echo "[dispatch] host=${HOST} run_id=${RUN_ID} shards=${NUM_SHARDS} cfg=${CFG}"

for ((k=0; k<NUM_SHARDS; k++)); do
  bash "${HERE}/stability_build_graph_shard.sh" "${HOST}" "${CFG}" "${k}" "${NUM_SHARDS}" "${RUN_ID}"
done

echo "[dispatch] done. logs under Result/BRACS/_stability_cellpose_logs/build_graph_windows/${RUN_ID}/ on ${HOST}"

