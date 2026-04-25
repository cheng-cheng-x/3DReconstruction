#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:?run_id}"
NUM_SHARDS="${2:-6}"

REMOTE_ROOT="/export/home/bs2021/haocheng/3DReconstruction"
PY="/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python"
CFG="${REMOTE_ROOT}/Code/BRACS/roi_preprocess/configs/bracs_roi_model_pred_v1.yaml"

cd "${REMOTE_ROOT}"
"${PY}" -m Code.BRACS.roi_preprocess.cli merge_pred_index -c "${CFG}" --run-id "${RUN_ID}" --num-shards "${NUM_SHARDS}"
echo "merged pred_index_all under meta/model_pred_elc_irg/${RUN_ID}/"

