#!/usr/bin/env bash
# 4000 patches/epoch, 100 epochs full train -> predict -> visualize-3d-nucell (same run_id).
# New RUN_ID: symlink Data from a sibling run under Ellipsoid_Layer_Continuation (relative ../../<old>/Ellipsoid_Layer_Continuation/Data).
# Cellpose at run root: ln -sfn ../<old>/Cellpose <new>/Cellpose
set -euo pipefail

# PyTorch DataLoader + workers uses many fds; interactive shells often have ulimit -n 1024.
HARD_NOFILE="$(ulimit -Hn 2>/dev/null || echo 4096)"
TARGET_NOFILE="$HARD_NOFILE"
if [ "${TARGET_NOFILE}" -gt 8192 ] 2>/dev/null; then TARGET_NOFILE=8192; fi
if ulimit -n "${TARGET_NOFILE}" 2>/dev/null; then
  echo "[preflight] ulimit -n -> $(ulimit -n) (hard ${HARD_NOFILE})"
else
  echo "[preflight] ulimit -n raise failed, left at $(ulimit -n) (hard ${HARD_NOFILE})" >&2
fi

ROOT="/export/home/bs2021/haocheng/3DReconstruction/Code/BRCA_V2"
PY="${PYTHON_BIN:-/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python}"
CFG="${CONFIG:-configs/v2/brca_elc_4000p100ep.yaml}"
RUN_ID="${RUN_ID:-brca_elc_4000p100ep_iso_grow_20260417}"
GPU_ID="${GPU_ID:-1}"

BASE="/export/home/bs2021/haocheng/3DReconstruction/Result/BRCA_V2/BRCA"
RUN_ROOT="${BASE}/${RUN_ID}"
mkdir -p "${RUN_ROOT}/Logs"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
unset ELC_PROFILE_TIMINGS || true
unset ELC_PROFILE_LOG_EVERY || true
export ELC_TRAIN_LOG_NAME="${ELC_TRAIN_LOG_NAME:-train_full_4000p_100ep.log}"

cd "$ROOT"
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA required"
print("[preflight] cuda ok", torch.cuda.device_count())
PY

CONSOLE_MAIN="${RUN_ROOT}/Logs/train_full_4000p_100ep_console.log"
CONSOLE_PRED="${RUN_ROOT}/Logs/predict_after_train_console.log"
CONSOLE_VIZ="${RUN_ROOT}/Logs/viz_nucell_after_train_console.log"

echo "[chain] train -> ${CONSOLE_MAIN}"
"$PY" -u main.py train-ellipsoid-layer-continuation \
  --config "$CFG" \
  --run-id "$RUN_ID" \
  --stage full \
  >"$CONSOLE_MAIN" 2>&1

echo "[chain] predict -> ${CONSOLE_PRED}"
"$PY" -u main.py predict-ellipsoid-layer-continuation \
  --config "$CFG" \
  --run-id "$RUN_ID" \
  >"$CONSOLE_PRED" 2>&1

echo "[chain] visualize-3d-nucell -> ${CONSOLE_VIZ}"
"$PY" -u main.py visualize-ellipsoid-layer-continuation-3d-nucell \
  --config "$CFG" \
  --run-id "$RUN_ID" \
  --limit "${VIZ_LIMIT:-20}" \
  >"$CONSOLE_VIZ" 2>&1

echo "[chain] done run_id=${RUN_ID}"
