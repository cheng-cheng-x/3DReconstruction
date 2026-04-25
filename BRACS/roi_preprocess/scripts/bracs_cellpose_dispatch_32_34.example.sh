#!/usr/bin/env bash
# 与 bracs_cellpose_dispatch_32_33.example.sh 相同思路，改用 32_lulab + 34_lulab（仍在 32–34 池内）：
#   shard 0 -> 32_lulab GPU 0
#   shard 1 -> 32_lulab GPU 1
#   shard 2 -> 34_lulab GPU 0
#   shard 3 -> 34_lulab GPU 1
set -euo pipefail

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
REMOTE_SCRIPTS="/export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/roi_preprocess/scripts"

echo "[dispatch] RUN_ID=${RUN_ID}"

ssh 32_lulab "bash -lc 'cd /export/home/bs2021/haocheng/3DReconstruction && export CUDA_VISIBLE_DEVICES=0 && bash ${REMOTE_SCRIPTS}/bracs_cellpose_tile_shard.sh 0 4 ${RUN_ID}'"

ssh 32_lulab "bash -lc 'cd /export/home/bs2021/haocheng/3DReconstruction && export CUDA_VISIBLE_DEVICES=1 && bash ${REMOTE_SCRIPTS}/bracs_cellpose_tile_shard.sh 1 4 ${RUN_ID}'"

ssh 34_lulab "bash -lc 'cd /export/home/bs2021/haocheng/3DReconstruction && export CUDA_VISIBLE_DEVICES=0 && bash ${REMOTE_SCRIPTS}/bracs_cellpose_tile_shard.sh 2 4 ${RUN_ID}'"

ssh 34_lulab "bash -lc 'cd /export/home/bs2021/haocheng/3DReconstruction && export CUDA_VISIBLE_DEVICES=1 && bash ${REMOTE_SCRIPTS}/bracs_cellpose_tile_shard.sh 3 4 ${RUN_ID}'"

echo "[dispatch] 已发起 4 路任务（32+34）。日志目录：Result/BRACS/roi_preprocess_tiles1000_v1/logs/"
