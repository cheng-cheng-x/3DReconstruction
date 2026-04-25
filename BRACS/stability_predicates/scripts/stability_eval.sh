#!/usr/bin/env bash
set -euo pipefail

# Run evaluation (match -> metrics -> report) locally on WSL.
#
# Usage:
#   bash stability_eval.sh <eval_yaml>

CFG="${1:?eval yaml required}"

PROJ_ROOT="/home/cheeng/remote_Reconstruction"
PY="${PROJ_ROOT}/.venv/bin/python"

if [[ ! -x "${PY}" ]]; then
  # fallback to system python
  PY="python"
fi

cd "${PROJ_ROOT}"

echo "[eval] cfg=${CFG}"
${PY} -m Code.BRACS.stability_predicates.stability_eval.cli match -c "${CFG}"
${PY} -m Code.BRACS.stability_predicates.stability_eval.cli metrics -c "${CFG}"
${PY} -m Code.BRACS.stability_predicates.stability_eval.cli report -c "${CFG}"

echo "[eval] done"

