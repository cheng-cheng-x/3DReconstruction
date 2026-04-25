# shellcheck shell=bash
# 被 bracs_cellpose_*.sh source；可按需覆盖变量。
# 项目根（含 Code/ Result/ Knowledge/）
: "${BRACS_PROJECT_ROOT:=/export/home/bs2021/haocheng/3DReconstruction}"
# Conda 环境 Python（绝对路径，见 Knowledge/Basic/hpc_environment_prompt.md）
: "${BRACS_PYTHON:=/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python}"
# Cellpose tiles 配置
: "${BRACS_CELLPOSE_CFG:=${BRACS_PROJECT_ROOT}/Code/BRACS/roi_preprocess/configs/bracs_roi_cellpose_tiles_v1.yaml}"
# 与 yaml 中 out_root 一致，用于日志目录
: "${BRACS_CELLPOSE_OUT:=/export/home/bs2021/haocheng/3DReconstruction/Result/BRACS/roi_preprocess_tiles1000_v1}"
