#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=bracs_cellpose_env.inc.sh
source "${SCRIPT_DIR}/bracs_cellpose_env.inc.sh"
cd "${BRACS_PROJECT_ROOT}"
META="${BRACS_CELLPOSE_OUT}/meta"
echo "[preflight] expect cellpose index shards under ${META}"
n=$(ls -1 "${META}"/cellpose_tiles_index_shard*of*.parquet 2>/dev/null | wc -l)
if [[ "${n}" -lt 1 ]]; then
  n=$(ls -1 "${META}"/cellpose_tiles_index_shard*of*.csv 2>/dev/null | wc -l)
fi
if [[ "${n}" -lt 1 ]]; then
  echo "[preflight] ERROR: no cellpose_tiles_index_shard* files" >&2
  exit 1
fi
echo "[preflight] found ${n} cellpose index shard file(s)"
"${BRACS_PYTHON}" -c "import numpy, pandas, yaml"
CFG="${BRACS_PROJECT_ROOT}/Code/BRACS/roi_preprocess/configs/bracs_roi_graph_tiles_v1.yaml"
if [[ ! -f "${CFG}" ]]; then
  echo "[preflight] ERROR: missing ${CFG}" >&2
  exit 1
fi
mkdir -p "${BRACS_CELLPOSE_OUT}/Graph" "${BRACS_CELLPOSE_OUT}/meta"
echo "[preflight] OK"
