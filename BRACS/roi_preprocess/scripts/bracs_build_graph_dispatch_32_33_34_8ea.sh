#!/usr/bin/env bash
# 三机 × 每机 8 进程 = 24 分片。需在已配置 ssh 别名的机器上执行。
# 用法:
#   RUN_ID=graph_tiles_20260422_manual bash bracs_build_graph_dispatch_32_33_34_8ea.sh
# 映射:
#   32_lulab: shard 0-7
#   33_lulab: shard 8-15
#   34_lulab: shard 16-23
set -euo pipefail
RUN_ID="${RUN_ID:-graph_tiles_$(date +%Y%m%d_%H%M%S)}"
NUM_SHARDS=24
PER_HOST=8
# 远端与 sshfs 工程根（见 Knowledge/Basic/hpc_environment_prompt.md）
BRACS_PROJECT_ROOT="${BRACS_PROJECT_ROOT:-/export/home/bs2021/haocheng/3DReconstruction}"
REMOTE_SHARD="${BRACS_PROJECT_ROOT}/Code/BRACS/roi_preprocess/scripts/bracs_build_graph_tile_shard.sh"
echo "[dispatch] RUN_ID=${RUN_ID} NUM_SHARDS=${NUM_SHARDS} REMOTE_SHARD=${REMOTE_SHARD}"

start_host_shards() {
  local host="$1"
  local base="$2"
  local i
  for i in $(seq 0 $((PER_HOST - 1))); do
    local s=$((base + i))
    echo "[dispatch] ${host} shard ${s}/${NUM_SHARDS}"
    ssh -o BatchMode=yes "${host}" "bash -lc 'bash ${REMOTE_SHARD} ${s} ${NUM_SHARDS} ${RUN_ID}'"
    sleep 0.3
  done
}

start_host_shards 32_lulab 0
start_host_shards 33_lulab 8
start_host_shards 34_lulab 16

echo "[dispatch] 已启动 ${NUM_SHARDS} 路。日志: Result/BRACS/roi_preprocess_tiles1000_v1/logs/build_graph_tiles/${RUN_ID}/"
echo "[dispatch] 合并（全部完成后）:"
echo "  python -m Code.BRACS.roi_preprocess.cli merge_graph_index -c Code/BRACS/roi_preprocess/configs/bracs_roi_graph_tiles_v1.yaml --num-shards 24 --log-run-id ${RUN_ID}"
