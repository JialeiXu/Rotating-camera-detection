#!/usr/bin/env bash
# Create and configure the yolo_master_ir conda environment (do NOT use base).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${CONDA_ENV_NAME:-yolo}"

cd "$ROOT"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda env '$ENV_NAME' already exists, reusing it."
else
  echo "Creating conda env '$ENV_NAME' from environment.yml ..."
  conda env create -f environment.yml -n "$ENV_NAME"
fi

conda activate "$ENV_NAME"

if [ ! -d third_party/YOLO-Master/.git ]; then
  echo "Cloning YOLO-Master ..."
  git clone --depth 1 https://github.com/Tencent/YOLO-Master.git third_party/YOLO-Master
fi

echo "Installing runtime deps (Tsinghua mirror) ..."
bash "$ROOT/scripts/install_deps.sh"

mkdir -p weights
if [ ! -f weights/YOLO-Master-EsMoE-N.pt ]; then
  echo "Downloading YOLO-Master-EsMoE-N.pt ..."
  wget -O weights/YOLO-Master-EsMoE-N.pt \
    "https://github.com/Tencent/YOLO-Master/releases/download/YOLO-Master-v26.02/YOLO-Master-EsMoE-N.pt"
fi

if [ ! -f weights/yolov5nu.pt ]; then
  echo "Downloading yolov5nu.pt (Ultralytics YOLOv5u) ..."
  wget -O weights/yolov5nu.pt \
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov5nu.pt"
fi

python -c "
import torch
from ultralytics import YOLO
from pathlib import Path
for name in ('weights/YOLO-Master-EsMoE-N.pt', 'weights/yolov5nu.pt'):
    YOLO(name)
    print('OK', name)
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
"

echo
echo "Done. Activate with:"
echo "  conda activate $ENV_NAME"
