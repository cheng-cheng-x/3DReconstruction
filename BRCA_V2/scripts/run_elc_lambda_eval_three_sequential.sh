#!/usr/bin/env bash
# Sequential: full train (100 ep, 4000 patches/ep, batch 1024) -> predict (smoke patches only) -> nucell viz (5) for three fixed lambda sets.
# Prereq: sibling run with Ellipsoid_Layer_Continuation/Data (default DATA_SRC_RUN).
set -euo pipefail

HARD_NOFILE="$(ulimit -Hn 2>/dev/null || echo 4096)"
TARGET_NOFILE="$HARD_NOFILE"
if [ "${TARGET_NOFILE}" -gt 8192 ] 2>/dev/null; then TARGET_NOFILE=8192; fi
ulimit -n "${TARGET_NOFILE}" 2>/dev/null || true

ROOT="${ROOT:-/export/home/bs2021/haocheng/3DReconstruction/Code/BRCA_V2}"
PY="${PYTHON_BIN:-/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python}"
BASE="${RESULT_BRCA:-/export/home/bs2021/haocheng/3DReconstruction/Result/BRCA_V2/BRCA}"
DATA_SRC_RUN="${DATA_SRC_RUN:-brca_elc_4000p100ep_iso_grow_20260417}"
GPU_ID="${GPU_ID:-0}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

CHAIN_LOG="${CHAIN_LOG:-${BASE}/_lambda_eval_three_chain.log}"
mkdir -p "$(dirname "$CHAIN_LOG")"
exec > >(tee -a "$CHAIN_LOG") 2>&1

cd "$ROOT"
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA required"
print("[preflight] cuda ok", torch.cuda.device_count())
PY

declare -a JOBS=(
  "configs/v2/brca_elc_lambda_eval_opt1.yaml|brca_elc_lambda_eval_opt1"
  "configs/v2/brca_elc_lambda_eval_opt2.yaml|brca_elc_lambda_eval_opt2"
  "configs/v2/brca_elc_lambda_eval_opt3.yaml|brca_elc_lambda_eval_opt3"
)

for job in "${JOBS[@]}"; do
  IFS='|' read -r cfg rid <<<"$job"
  RUN_ROOT="${BASE}/${rid}"
  echo "========== ${rid} =========="
  mkdir -p "${RUN_ROOT}/Logs" "${RUN_ROOT}/Ellipsoid_Layer_Continuation"
  if [ ! -e "${RUN_ROOT}/Ellipsoid_Layer_Continuation/Data" ]; then
    ln -sfn "../../${DATA_SRC_RUN}/Ellipsoid_Layer_Continuation/Data" "${RUN_ROOT}/Ellipsoid_Layer_Continuation/Data"
  fi

  echo "[train full] ${cfg} ${rid}"
  export ELC_TRAIN_LOG_NAME="train_full_${rid}.log"
  "$PY" -u main.py train-ellipsoid-layer-continuation --config "$cfg" --run-id "$rid" --stage full
  unset ELC_TRAIN_LOG_NAME || true

  echo "[predict smoke patches only] ${cfg} ${rid}"
  "$PY" -u main.py predict-ellipsoid-layer-continuation --config "$cfg" --run-id "$rid"

  echo "[viz nucell limit=5] ${cfg} ${rid}"
  "$PY" -u main.py visualize-ellipsoid-layer-continuation-3d-nucell --config "$cfg" --run-id "$rid" --limit 5

  echo "[done] ${rid}"
done

echo "[all done] chain_log=${CHAIN_LOG}"
