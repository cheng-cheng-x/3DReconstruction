#!/usr/bin/env bash
# 在 HPC 上重跑 stability_eval：metrics -> report -> edge（含 edge_plot / edge_stats）。
# 使用 reconstruct 环境绝对路径（见 stability_env.inc.sh）。
# 用法（在任意可 ssh 的机器上）:
#   ssh 33_lulab bash /export/home/bs2021/haocheng/3DReconstruction/Code/BRACS/stability_predicates/scripts/stability_rerun_metrics_report_edge_hpc.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${HERE}/stability_env.inc.sh"

cd "${PROJ_ROOT}"
echo "[stability_rerun] host=$(hostname) cwd=$(pwd)"
echo "[stability_rerun] PY_BIN=${PY_BIN}"
test -x "${PY_BIN}"
"${PY_BIN}" -V

CFGS=(
  "${PROJ_ROOT}/Code/BRACS/stability_predicates/configs/eval_overlap_v1.yaml"
  "${PROJ_ROOT}/Code/BRACS/stability_predicates/configs/eval_multiscale_500vs1000_v1.yaml"
  "${PROJ_ROOT}/Code/BRACS/stability_predicates/configs/eval_multiscale_2000vs1000_v1.yaml"
)

for cfg in "${CFGS[@]}"; do
  echo "========== ${cfg} =========="
  test -f "${cfg}"
  "${PY_BIN}" -m Code.BRACS.stability_predicates.stability_eval.cli metrics -c "${cfg}"
  "${PY_BIN}" -m Code.BRACS.stability_predicates.stability_eval.cli report -c "${cfg}"
  "${PY_BIN}" -m Code.BRACS.stability_predicates.stability_eval.cli edge -c "${cfg}"
  "${PY_BIN}" -m Code.BRACS.stability_predicates.stability_eval.cli edge_plot -c "${cfg}"
  "${PY_BIN}" -m Code.BRACS.stability_predicates.stability_eval.cli edge_stats -c "${cfg}"
done

echo "[stability_rerun] done"
