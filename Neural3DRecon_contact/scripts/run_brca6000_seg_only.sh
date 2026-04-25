#!/usr/bin/env bash
set -euo pipefail

ROOT=/export/home/bs2021/haocheng/3DReconstruction
cd "$ROOT"

source ~/Haocheng/Program/miniconda3/etc/profile.d/conda.sh
conda activate reconstruct

python Code/Neural3DRecon/main.py patchify-brca1000-svs \
  --config Code/Neural3DRecon/configs/patchify_brca_svs_300.yaml

python Code/Neural3DRecon/main.py segment-nuclei \
  --config Code/Neural3DRecon/configs/baseline6000_cellpose_only.yaml \
  --run-id brca6000_cellpose_seg_v1
