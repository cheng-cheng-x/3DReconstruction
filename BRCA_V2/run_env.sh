#!/usr/bin/env bash
# Use reconstruct env Python explicitly (conda activate is unreliable under nohup/cron).
export PYTHON_BIN="${PYTHON_BIN:-/export/home/bs2021/Haocheng/Program/miniconda3/envs/reconstruct/bin/python}"
cd "$(dirname "$0")"
exec "$PYTHON_BIN" "$@"
