#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash stability_build_graph_shard.sh <host> <config_yaml> <shard_idx> <num_shards> <run_id>
#
# Runs one build_graph_windows shard on a remote host via nohup.
# Follows the HPC guidance: fixed entrypoint + preflight + explicit log dirs.

HOST="${1:?host required}"
CFG="${2:?config yaml required}"
SHARD_IDX="${3:?shard_idx required}"
NUM_SHARDS="${4:?num_shards required}"
RUN_ID="${5:?run_id required}"

PROJ_ROOT="/export/home/bs2021/haocheng/3DReconstruction"
SCRIPT_DIR="${PROJ_ROOT}/Code/BRACS/stability_predicates/scripts"
REMOTE_LOG_DIR="${PROJ_ROOT}/Result/BRACS/_stability_cellpose_logs/build_graph_windows/${RUN_ID}"

for attempt in 1 2 3 4 5; do
  if ssh "${HOST}" "bash -lc '
    set -euo pipefail
    source \"${SCRIPT_DIR}/stability_env.inc.sh\"
    bash \"${SCRIPT_DIR}/stability_preflight.sh\" \"${CFG}\"

    cd \"${PROJ_ROOT}\"
    mkdir -p \"${REMOTE_LOG_DIR}\"

    nohup bash -lc \"
      set -euo pipefail
      cd \\\"${PROJ_ROOT}\\\"
      \\\"\\\$PY_BIN\\\" -m Code.BRACS.stability_predicates.cli build_graph_windows -c \\\"${CFG}\\\" --shard-idx ${SHARD_IDX} --num-shards ${NUM_SHARDS} --log-run-id \\\"${RUN_ID}\\\"
    \" > \"${REMOTE_LOG_DIR}/shard${SHARD_IDX}of${NUM_SHARDS}.log\" 2>&1 &

    echo PID:\$!
    sleep 1
    tail -n 5 \"${REMOTE_LOG_DIR}/shard${SHARD_IDX}of${NUM_SHARDS}.log\" || true
  '"; then
    exit 0
  fi
  echo "[warn] ssh failed (attempt ${attempt}/5), retrying..." >&2
  sleep 2
done
echo "[error] ssh failed after retries" >&2
exit 1

