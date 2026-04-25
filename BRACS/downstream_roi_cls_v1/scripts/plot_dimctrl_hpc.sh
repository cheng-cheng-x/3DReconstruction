#!/usr/bin/env bash
set -euo pipefail

# Redraw dim-control comparison figures (f2d vs f2d_dummy vs all) on HPC.
# Follows Knowledge/Basic/hpc_environment_prompt.md + hpc_ssh_run.md:
#   - project root under /export/home/bs2021/haocheng/3DReconstruction
#   - conda reconstruct via absolute path (do not mutate the env)
#   - short entry: run this script over ssh instead of a long inline ssh command
#
# Usage on your laptop (example host 34_lulab):
#   ssh 34_lulab 'bash /export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/downstream_roi_cls_v1/scripts/plot_dimctrl_hpc.sh'
#
# Optional env:
#   BRACS_PROJECT_ROOT   default: /export/home/bs2021/haocheng/3DReconstruction
#   BRACS_DIMCTRL_OUT    default: Result/BRACS/downstream_roi_cls_v1_dimctrl  (relative to ROOT)

ROOT="${BRACS_PROJECT_ROOT:-/export/home/bs2021/haocheng/3DReconstruction}"
OUT_REL="${BRACS_DIMCTRL_OUT:-Result/BRACS/downstream_roi_cls_v1_dimctrl}"
if [[ "${OUT_REL}" = /* ]]; then
  OUT_ROOT="${OUT_REL}"
else
  OUT_ROOT="${ROOT}/${OUT_REL}"
fi

cd "${ROOT}"
export PYTHONPATH="${ROOT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

if [[ ! -f "${OUT_ROOT}/metrics/ablation_table.csv" ]]; then
  echo "[plot_dimctrl_hpc] ERROR: missing ${OUT_ROOT}/metrics/ablation_table.csv" >&2
  exit 1
fi

if [[ -f "/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh"
  conda activate "/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct"
fi

echo "[plot_dimctrl_hpc] root=${ROOT} out_root=${OUT_ROOT}"
python -m Code.BRACS.downstream_roi_cls_v1.plot_dimctrl_cli --out-root "${OUT_ROOT}"
echo "[plot_dimctrl_hpc] done -> ${OUT_ROOT}/figs/dimctrl_*.png"
