#!/usr/bin/env bash
# 多机多卡示例（对齐 Knowledge/Basic/hpc_ssh_run.md §5.2）：
# 常规节点 32/33/34 各 2×P100 → 4 个 shard 映射为：
#
#   shard 0 -> 32_lulab GPU 0
#   shard 1 -> 32_lulab GPU 1
#   shard 2 -> 33_lulab GPU 0
#   shard 3 -> 33_lulab GPU 1
#
# 用法（在**你本机**，且 ~/.ssh/config 已配置 Host 别名）：
#   RUN_ID=myrun20260422 bash bracs_cellpose_dispatch_32_33.example.sh
#
# 若要用 34_lulab 替换其中一台，只改下面 ssh 行里的主机名即可。
set -euo pipefail

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
REMOTE_SCRIPTS="/export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/roi_preprocess/scripts"

echo "[dispatch] RUN_ID=${RUN_ID}"
echo "[dispatch] 将分别在 32_lulab / 33_lulab 上各起 2 个 shard；请先在各机手动跑一次 preflight："
echo "  ssh 32_lulab 'bash ${REMOTE_SCRIPTS}/bracs_cellpose_preflight.sh'"
echo "  ssh 33_lulab 'bash ${REMOTE_SCRIPTS}/bracs_cellpose_preflight.sh'"

ssh 32_lulab "bash -lc 'cd /export/home/bs2021/haocheng/3DReconstruction && export CUDA_VISIBLE_DEVICES=0 && bash ${REMOTE_SCRIPTS}/bracs_cellpose_tile_shard.sh 0 4 ${RUN_ID}'"

ssh 32_lulab "bash -lc 'cd /export/home/bs2021/haocheng/3DReconstruction && export CUDA_VISIBLE_DEVICES=1 && bash ${REMOTE_SCRIPTS}/bracs_cellpose_tile_shard.sh 1 4 ${RUN_ID}'"

ssh 33_lulab "bash -lc 'cd /export/home/bs2021/haocheng/3DReconstruction && export CUDA_VISIBLE_DEVICES=0 && bash ${REMOTE_SCRIPTS}/bracs_cellpose_tile_shard.sh 2 4 ${RUN_ID}'"

ssh 33_lulab "bash -lc 'cd /export/home/bs2021/haocheng/3DReconstruction && export CUDA_VISIBLE_DEVICES=1 && bash ${REMOTE_SCRIPTS}/bracs_cellpose_tile_shard.sh 3 4 ${RUN_ID}'"

echo "[dispatch] 已发起 4 路任务。健康检查：各机 tail -f Result/BRACS/roi_preprocess_tiles1000_v1/logs/nohup_cellpose_shard*_${RUN_ID}.log"
echo "[dispatch] nvidia-smi 应显示对应 GPU 有进程。"
