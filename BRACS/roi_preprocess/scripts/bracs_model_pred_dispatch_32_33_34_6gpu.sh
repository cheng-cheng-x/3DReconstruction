#!/usr/bin/env bash
# Dispatch 6 shards to 32-34 (2 GPUs each): num_shards=6.
#
# Mapping:
#   shard0 -> 32 gpu0
#   shard1 -> 32 gpu1
#   shard2 -> 33 gpu0
#   shard3 -> 33 gpu1
#   shard4 -> 34 gpu0
#   shard5 -> 34 gpu1
set -euo pipefail

RUN_ID="${RUN_ID:-pred_elc_irg_$(date +%Y%m%d_%H%M%S)}"
NUM_SHARDS=6
REMOTE_ROOT="/export/home/bs2021/haocheng/3DReconstruction"
REMOTE_SCRIPTS="${REMOTE_ROOT}/Code/BRACS/roi_preprocess/scripts"

echo "[dispatch] RUN_ID=${RUN_ID} NUM_SHARDS=${NUM_SHARDS}"

ssh 32_lulab "bash -lc 'bash ${REMOTE_SCRIPTS}/bracs_model_pred_preflight.sh'"
ssh 33_lulab "bash -lc 'bash ${REMOTE_SCRIPTS}/bracs_model_pred_preflight.sh'"
ssh 34_lulab "bash -lc 'bash ${REMOTE_SCRIPTS}/bracs_model_pred_preflight.sh'"

ssh 32_lulab "bash -lc 'export CUDA_VISIBLE_DEVICES=0; bash ${REMOTE_SCRIPTS}/bracs_model_pred_tile_shard.sh 0 ${NUM_SHARDS} ${RUN_ID}'"
ssh 32_lulab "bash -lc 'export CUDA_VISIBLE_DEVICES=1; bash ${REMOTE_SCRIPTS}/bracs_model_pred_tile_shard.sh 1 ${NUM_SHARDS} ${RUN_ID}'"
ssh 33_lulab "bash -lc 'export CUDA_VISIBLE_DEVICES=0; bash ${REMOTE_SCRIPTS}/bracs_model_pred_tile_shard.sh 2 ${NUM_SHARDS} ${RUN_ID}'"
ssh 33_lulab "bash -lc 'export CUDA_VISIBLE_DEVICES=1; bash ${REMOTE_SCRIPTS}/bracs_model_pred_tile_shard.sh 3 ${NUM_SHARDS} ${RUN_ID}'"
ssh 34_lulab "bash -lc 'export CUDA_VISIBLE_DEVICES=0; bash ${REMOTE_SCRIPTS}/bracs_model_pred_tile_shard.sh 4 ${NUM_SHARDS} ${RUN_ID}'"
ssh 34_lulab "bash -lc 'export CUDA_VISIBLE_DEVICES=1; bash ${REMOTE_SCRIPTS}/bracs_model_pred_tile_shard.sh 5 ${NUM_SHARDS} ${RUN_ID}'"

echo "[dispatch] started 6 shards. logs under Result/BRACS/roi_preprocess_tiles1000_v1/logs/model_pred_elc_irg/${RUN_ID}/"
echo "[dispatch] merge after finish:"
echo "  ${REMOTE_ROOT}/Code/BRACS/roi_preprocess/scripts/bracs_model_pred_merge.sh ${RUN_ID}"

