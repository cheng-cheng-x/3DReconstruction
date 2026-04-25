#!/usr/bin/env bash
set -euo pipefail

: "${BRACS_PROJECT_ROOT:=/export/home/bs2021/haocheng/3DReconstruction}"
: "${BRACS_PYTHON:=/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python}"
: "${BRACS_PRED_CFG:=${BRACS_PROJECT_ROOT}/Code/BRACS/roi_preprocess/configs/bracs_roi_model_pred_v1.yaml}"

