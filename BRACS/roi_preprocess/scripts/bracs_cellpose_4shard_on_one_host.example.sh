#!/usr/bin/env bash
# 示例：在**同一台** 32/33/34 节点上起 4 个进程，各占一张 GPU（需该节点有 ≥4 GPU；常规节点为 2×P100 时请勿用本脚本）。
# 常规 2 卡节点请用 bracs_cellpose_dispatch_32_33.example.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

bash "${SCRIPT_DIR}/bracs_cellpose_preflight.sh"

export CUDA_VISIBLE_DEVICES=0
bash "${SCRIPT_DIR}/bracs_cellpose_tile_shard.sh" 0 4 "${RUN_ID}" &
sleep 2
export CUDA_VISIBLE_DEVICES=1
bash "${SCRIPT_DIR}/bracs_cellpose_tile_shard.sh" 1 4 "${RUN_ID}" &
sleep 2
export CUDA_VISIBLE_DEVICES=2
bash "${SCRIPT_DIR}/bracs_cellpose_tile_shard.sh" 2 4 "${RUN_ID}" &
sleep 2
export CUDA_VISIBLE_DEVICES=3
bash "${SCRIPT_DIR}/bracs_cellpose_tile_shard.sh" 3 4 "${RUN_ID}" &

wait
echo "all shards started (if 4 GPUs available). Check logs under BRACS_CELLPOSE_OUT/logs/"
