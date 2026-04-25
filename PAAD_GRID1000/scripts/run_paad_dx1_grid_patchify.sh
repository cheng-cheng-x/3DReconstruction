#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/export/home/bs2021/haocheng/3DReconstruction"
CONDA_SH="/export/home/bs2021/Haocheng/Program/miniconda3/etc/profile.d/conda.sh"
ENV_NAME="reconstruct"

cd "$REPO_ROOT"
source "$CONDA_SH"
conda activate "$ENV_NAME"

python Code/PAAD_GRID1000/main.py patchify-svs --config Code/PAAD_GRID1000/configs/v2/paad_dx1_grid1000.yaml
