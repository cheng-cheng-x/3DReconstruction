#!/usr/bin/env bash
set -euo pipefail
ROOT="/export/home/bs2021/haocheng/3DReconstruction/Code/BRCA_V2"
PY="${PYTHON_BIN:-/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python}"
RUN_ID="${RUN_ID:-brca_ellipsoid_layercontinuation_20260416}"
GPU_ID="${GPU_ID:-0}"
LIMIT="${LIMIT:-20}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
cd "$ROOT"
"$PY" main.py visualize-ellipsoid-layer-continuation-3d \
  --config configs/v2/brca.yaml \
  --run-id "$RUN_ID" \
  --limit "$LIMIT"
"$PY" main.py visualize-ellipsoid-layer-continuation-3d-nucell \
  --config configs/v2/brca.yaml \
  --run-id "$RUN_ID" \
  --limit "$LIMIT"
