#!/usr/bin/env bash
set -euo pipefail
echo "== which python ==" 
command -v python || true
PY="${PYTHON_BIN:-/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python}"
"$PY" -V
echo "== nvidia-smi =="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader || true
