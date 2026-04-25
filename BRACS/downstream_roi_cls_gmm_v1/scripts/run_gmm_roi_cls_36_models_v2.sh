#!/usr/bin/env bash
set -euo pipefail

# BRACS RoI — GMM v2 (K=3) expanded models on 36_lulab.
# Follows Knowledge/Basic/hpc_environment_prompt.md + hpc_ssh_run.md.
#
# Example:
#   ssh 36_lulab 'bash /export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/downstream_roi_cls_gmm_v1/scripts/run_gmm_roi_cls_36_models_v2.sh'
#
# Optional env:
#   BRACS_PROJECT_ROOT   default: /export/home/bs2021/haocheng/3DReconstruction
#   BRACS_GMM_CFG        default: Code/BRACS/downstream_roi_cls_gmm_v1/configs/roi_cls_gmm_v1_models_v2.yaml
#   BRACS_GMM_WORKERS    default: 32
#   BRACS_GMM_RUN_ID     default: gmm_models_v2_YYYYMMDD_HHMMSS

ROOT="${BRACS_PROJECT_ROOT:-/export/home/bs2021/haocheng/3DReconstruction}"
CFG_REL="${BRACS_GMM_CFG:-Code/BRACS/downstream_roi_cls_gmm_v1/configs/roi_cls_gmm_v1_models_v2.yaml}"
WORKERS="${BRACS_GMM_WORKERS:-32}"

if [[ "${CFG_REL}" = /* ]]; then
  CFG_ABS="${CFG_REL}"
else
  CFG_ABS="${ROOT}/${CFG_REL}"
fi

cd "${ROOT}"
export BRACS_PROJECT_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export CUDA_VISIBLE_DEVICES=

echo "[run_gmm_roi_cls_36_models_v2] root=${ROOT} cfg=${CFG_ABS} workers=${WORKERS}"

if [[ ! -f "${CFG_ABS}" ]]; then
  echo "[run_gmm_roi_cls_36_models_v2] ERROR: config not found: ${CFG_ABS}" >&2
  exit 1
fi

export BRACS_GMM_CFG_ABS="${CFG_ABS}"
OUT_ROOT="$(python - <<'PY'
import os, sys
from pathlib import Path
sys.path.insert(0, os.environ["BRACS_PROJECT_ROOT"])
from Code.BRACS.downstream_roi_cls_gmm_v1.io_utils import load_config, map_project_path, resolve_pred_index_parquet
cfgp = Path(os.environ["BRACS_GMM_CFG_ABS"])
raw = load_config(cfgp)
ncr = map_project_path(Path(raw["ncr_parquet"]).expanduser()).resolve()
pred = resolve_pred_index_parquet(str(raw["pred_index_parquet"]))
out_root = map_project_path(Path(raw["out_root"]).expanduser()).resolve()
for label, p in [("ncr_parquet", ncr), ("pred_index_all.parquet", pred)]:
    if not p.is_file():
        print(f"[run_gmm_roi_cls_36_models_v2] ERROR: missing {label}: {p}", file=sys.stderr)
        sys.exit(1)
out_root.mkdir(parents=True, exist_ok=True)
print(out_root)
PY
)"
echo "[run_gmm_roi_cls_36_models_v2] out_root=${OUT_ROOT}"

if [[ -f "/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh"
  conda activate "/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct"
fi

RUN_ID="${BRACS_GMM_RUN_ID:-gmm_models_v2_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/run_${RUN_ID}.log"

echo "[run_gmm_roi_cls_36_models_v2] starting nohup -> ${LOG_FILE}"
nohup python -u -m Code.BRACS.downstream_roi_cls_gmm_v1.cli all \
  --config "${CFG_ABS}" \
  --workers "${WORKERS}" \
  >>"${LOG_FILE}" 2>&1 &
PID=$!
echo "[run_gmm_roi_cls_36_models_v2] pid=${PID} (poll until exit)"

while kill -0 "${PID}" 2>/dev/null; do
  sleep 30
done

set +e
wait "${PID}"
EXIT_CODE=$?
set -e
echo "[run_gmm_roi_cls_36_models_v2] process finished exit_code=${EXIT_CODE}"
tail -n 80 "${LOG_FILE}" || true
test "${EXIT_CODE}" -eq 0

test -f "${OUT_ROOT}/meta/eval_manifest.json"
echo "[run_gmm_roi_cls_36_models_v2] outputs:"
ls -la "${OUT_ROOT}/metrics/metrics_long.csv" 2>/dev/null || true
ls -la "${OUT_ROOT}/figs"/gmm_metrics_roc_auc_*_grouped_T3T7.png 2>/dev/null || true
echo "[run_gmm_roi_cls_36_models_v2] done"

