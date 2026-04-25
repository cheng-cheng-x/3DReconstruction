#!/usr/bin/env bash
set -euo pipefail
ROOT="/export/home/bs2021/haocheng/3DReconstruction/Code/BRCA_V2"
PY="${PYTHON_BIN:-/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python}"
RUN_ID="${RUN_ID:-brca_ellipsoid_layercontinuation_20260416}"
GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
cd "$ROOT"
# Hard fail if this runtime cannot see CUDA.
"$PY" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("FATAL: torch.cuda.is_available() is False; refuse to start training on CPU.")
print(f"[preflight] torch={torch.__version__} cuda={torch.version.cuda} visible_devices={torch.cuda.device_count()}")
PY
exec "$PY" main.py train-ellipsoid-layer-continuation \
  --config configs/v2/brca.yaml \
  --run-id "$RUN_ID" \
  --stage smoke
