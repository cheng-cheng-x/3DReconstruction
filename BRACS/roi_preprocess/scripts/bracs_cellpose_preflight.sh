#!/usr/bin/env bash
# Preflight：在目标节点上执行（32–34 等），任一失败则 exit 1。
# 用法：bash bracs_cellpose_preflight.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=bracs_cellpose_env.inc.sh
source "${SCRIPT_DIR}/bracs_cellpose_env.inc.sh"

echo "[preflight] BRACS_PROJECT_ROOT=${BRACS_PROJECT_ROOT}"
echo "[preflight] BRACS_PYTHON=${BRACS_PYTHON}"
echo "[preflight] BRACS_CELLPOSE_CFG=${BRACS_CELLPOSE_CFG}"

if [[ ! -x "${BRACS_PYTHON}" ]]; then
  echo "[preflight] ERROR: python not executable: ${BRACS_PYTHON}" >&2
  exit 1
fi

if [[ ! -f "${BRACS_CELLPOSE_CFG}" ]]; then
  echo "[preflight] ERROR: config missing: ${BRACS_CELLPOSE_CFG}" >&2
  exit 1
fi

cd "${BRACS_PROJECT_ROOT}"

echo "[preflight] python version:"
"${BRACS_PYTHON}" -V

echo "[preflight] cellpose import:"
"${BRACS_PYTHON}" -c "import cellpose; import importlib.metadata as m; print('cellpose', m.version('cellpose'))"

echo "[preflight] CLI help (cellpose_tiles):"
"${BRACS_PYTHON}" -m Code.BRACS.roi_preprocess.cli cellpose_tiles --help >/dev/null

ORG_ROOT="/export/home/bs2021/haocheng/Data/3DReconstruction/BRACS/Organized_v1"
MANIFEST="${ORG_ROOT}/meta/roi_patches_strict_manifest.csv"
if [[ ! -f "${MANIFEST}" ]]; then
  echo "[preflight] ERROR: tiles manifest missing: ${MANIFEST}" >&2
  exit 1
fi
echo "[preflight] manifest OK: ${MANIFEST} ($(wc -l < "${MANIFEST}") lines)"

mkdir -p "${BRACS_CELLPOSE_OUT}/logs" "${BRACS_CELLPOSE_OUT}/meta" "${BRACS_CELLPOSE_OUT}/Cellpose/masks_npy"
touch "${BRACS_CELLPOSE_OUT}/logs/.write_test" && rm -f "${BRACS_CELLPOSE_OUT}/logs/.write_test"
echo "[preflight] out_root writable: ${BRACS_CELLPOSE_OUT}"

echo "[preflight] GPU:"
nvidia-smi -L || true
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true

echo "[preflight] OK"
