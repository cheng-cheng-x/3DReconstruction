#!/usr/bin/env bash
set -euo pipefail

# Dispatch 6 shards onto 32/33/34 (2 GPUs each).
#
# Usage:
#   bash stability_cellpose_dispatch_32_33_34_6gpu.sh /abs/path/to/config.yaml

CFG="${1:-}"
if [[ -z "${CFG}" ]]; then
  echo "Usage: $0 /abs/path/to/config.yaml" >&2
  exit 2
fi

HOSTS=("32_lulab" "33_lulab" "34_lulab")
NUM_SHARDS=6

SCRIPT="/export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/stability_predicates/scripts/stability_cellpose_shard.sh"

echo "[dispatch] cfg=${CFG}"

declare -a MAPPING=(
  "0 32_lulab 0"
  "1 32_lulab 1"
  "2 33_lulab 0"
  "3 33_lulab 1"
  "4 34_lulab 0"
  "5 34_lulab 1"
)

for m in "${MAPPING[@]}"; do
  SHARD="$(echo "${m}" | awk '{print $1}')"
  HOST="$(echo "${m}" | awk '{print $2}')"
  GPU="$(echo "${m}" | awk '{print $3}')"
  echo "[dispatch] shard=${SHARD} host=${HOST} gpu=${GPU}"
  ssh "${HOST}" "bash \"${SCRIPT}\" \"${CFG}\" \"${SHARD}\" \"${NUM_SHARDS}\" \"${GPU}\""
done

echo "[dispatch] submitted all shards"

