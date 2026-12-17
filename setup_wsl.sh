#!/usr/bin/env bash
# Run inside Ubuntu WSL2. Installs an isolated env; never changes ComfyUI's Python.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${1:-$HOME/campus-env}"
command -v conda >/dev/null || { echo 'Install Miniforge in WSL and initialize conda before running.'; exit 1; }
command -v nvcc >/dev/null || { echo 'Install CUDA Toolkit 12.8 inside WSL (not a Linux GPU driver). See README.'; exit 1; }
command -v git >/dev/null || { echo 'Install git and build-essential inside WSL.'; exit 1; }
nvidia-smi
nvcc --version
if ! nvcc --version | grep -q 'release 12.8'; then
  echo 'This setup expects CUDA Toolkit 12.8 to match the NKSR PyTorch build.'; exit 1
fi
if [[ ! -x "$ENV_DIR/bin/python" ]]; then conda create -y -p "$ENV_DIR" python=3.11 pip; fi
PY="$ENV_DIR/bin/python"
"$PY" -m pip install --upgrade pip setuptools wheel ninja
"$PY" -m pip install 'torch==2.7.0' 'torchvision==0.22.0' --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install 'torch-scatter' --only-binary=:all: -f 'https://data.pyg.org/whl/torch-2.7.0+cu128.html'
"$PY" -m pip install -r "$ROOT/requirements-worker.txt" 'python-pycg>=1.0.1' matplotlib GitPython pyntcloud plyfile
SRC="$HOME/campus-nksr-src"
if [[ ! -d "$SRC/.git" ]]; then git clone https://github.com/nv-tlabs/NKSR.git "$SRC"; fi
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2
"$PY" -m pip install --no-build-isolation "$SRC/package"
"$PY" "$ROOT/probe.py" --require-ai
printf '\nWorker Python: %s\nUse this exact path in the ComfyUI node.\n' "$PY"
