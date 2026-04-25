#!/usr/bin/env bash
set -euo pipefail

# BRACS RoI classification (v1). Run on HPC under reconstruct (see Knowledge/Basic/hpc_environment_prompt.md).
# Typical nodes: 32_lulab / 33_lulab / 34_lulab; SSH invocation pattern: Knowledge/Basic/hpc_ssh_run.md.
# Usage (from repo root on HPC):
#   export BRACS_PROJECT_ROOT=/export/home/bs2021/haocheng/3DReconstruction
#   bash Code/BRACS/downstream_roi_cls_v1/scripts/bracs_roi_cls_run.sh \
#     Code/BRACS/downstream_roi_cls_v1/configs/roi_cls_v1.yaml

CFG="${1:-Code/BRACS/downstream_roi_cls_v1/configs/roi_cls_v1.yaml}"
ROOT="${BRACS_PROJECT_ROOT:-/export/home/bs2021/haocheng/3DReconstruction}"
WORKERS="${BRACS_ROI_CLS_WORKERS:-32}"

cd "${ROOT}"
export PYTHONPATH="${ROOT}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Avoid over-subscription / rare hangs in some sklearn OpenMP paths (notably HGBDT).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

if [[ -f "/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh"
  conda activate "/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct"
fi

RUN_ID="${BRACS_ROI_CLS_RUN_ID:-roi_cls_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${ROOT}/Result/BRACS/downstream_roi_cls_v1/logs"
mkdir -p "${LOG_DIR}"

echo "[bracs_roi_cls_run] run_id=${RUN_ID} root=${ROOT} cfg=${CFG} workers=${WORKERS}"

python -m Code.BRACS.downstream_roi_cls_v1.cli all \
  --config "${CFG}" \
  --workers "${WORKERS}" \
  2>&1 | tee "${LOG_DIR}/run_${RUN_ID}.log"

echo "[bracs_roi_cls_run] done log=${LOG_DIR}/run_${RUN_ID}.log"
