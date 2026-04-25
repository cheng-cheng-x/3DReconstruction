#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/stability_env.inc.sh"

CFG="${1:-}"
if [[ -z "${CFG}" ]]; then
  echo "Usage: $0 /path/to/config.yaml" >&2
  exit 2
fi

cd "${PROJ_ROOT}"

echo "[preflight] host=$(hostname) cwd=$(pwd)"
echo "[preflight] python=${PY_BIN}"
test -x "${PY_BIN}"

echo "[preflight] python -V"
"${PY_BIN}" -V

echo "[preflight] check import cellpose"
"${PY_BIN}" -c "import cellpose; import cellpose.models; print('cellpose_ok')"

echo "[preflight] check config exists: ${CFG}"
test -f "${CFG}"

echo "[preflight] nvidia-smi"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || echo "nvidia-smi not found (cpu only?)"

echo "[preflight] ok"

