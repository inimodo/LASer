#!/usr/bin/env bash
# OPTIONAL CPU segmentation: runs separately from CUDA/NKSR to avoid ABI mismatch.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${1:-$HOME/campus-seg-env}"
command -v conda >/dev/null || { echo 'Install/initialize Miniforge first.'; exit 1; }
if [[ ! -x "$ENV_DIR/bin/python" ]]; then conda create -y -p "$ENV_DIR" python=3.11 pip; fi
PY="$ENV_DIR/bin/python"
"$PY" -m pip install 'torch==2.2.2' --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install 'numpy<2' 'open3d-cpu==0.19.0' pyyaml scikit-learn pandas matplotlib tensorboard tqdm addict easydict joblib
"$PY" -c 'import open3d.ml.torch as ml; print("Open3D-ML",ml.models.RandLANet)'
printf '\nSegmentation Python: %s\nDownload the corresponding YAML and pretrained weights from the official Open3D-ML model zoo.\n' "$PY"
