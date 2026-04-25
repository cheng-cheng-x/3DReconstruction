#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/bracs_model_pred_env.inc.sh"

echo "[preflight] BRACS_PROJECT_ROOT=${BRACS_PROJECT_ROOT}"
echo "[preflight] BRACS_PYTHON=${BRACS_PYTHON}"
echo "[preflight] BRACS_PRED_CFG=${BRACS_PRED_CFG}"

test -x "${BRACS_PYTHON}"
test -f "${BRACS_PRED_CFG}"

cd "${BRACS_PROJECT_ROOT}"
"${BRACS_PYTHON}" -V
"${BRACS_PYTHON}" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"${BRACS_PYTHON}" -m Code.BRACS.roi_preprocess.cli predict_tiles_raw --help >/dev/null

echo "[preflight] GPU:"
nvidia-smi -L || true
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true

echo "[preflight] OK"

