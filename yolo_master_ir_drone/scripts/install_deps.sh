#!/usr/bin/env bash
# Tsinghua pip: install one package at a time with per-package timeout.
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${CONDA_ENV_NAME:-yolo}"
YOLO_BIN="$(conda info --base)/envs/$ENV_NAME/bin"
PIP_CONF="$ROOT/pip-tsinghua.conf"
PKG_TIMEOUT="${PKG_TIMEOUT_SEC:-180}"

export PIP_CONFIG_FILE="$PIP_CONF"

pip_install_one() {
  local pkg="$1"
  echo ">>> pip install $pkg (timeout ${PKG_TIMEOUT}s)"
  if timeout "$PKG_TIMEOUT" "$YOLO_BIN/pip" install --no-cache-dir "$pkg"; then
    echo ">>> $pkg OK"
    return 0
  fi
  echo ">>> $pkg FAILED" >&2
  return 1
}

if [[ ! -x "$YOLO_BIN/python" ]]; then
  echo "Missing conda env: $ENV_NAME" >&2
  exit 1
fi

# Keep CUDA PyTorch (avoid conda CPU build). Run once after creating env.
install_pytorch_cuda() {
  echo ">>> install PyTorch cu124 via pip"
  "$YOLO_BIN/pip" install --no-cache-dir \
    torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu124
}

if ! "$YOLO_BIN/python" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  install_pytorch_cuda
fi

DEPS=(matplotlib scipy psutil polars ultralytics-thop opencv-python seaborn pandas tqdm)
for pkg in "${DEPS[@]}"; do
  pip_install_one "$pkg" || {
    if [[ "$pkg" == "opencv-python" ]]; then
      echo ">>> fallback: opencv-python-headless"
      pip_install_one opencv-python-headless || exit 1
    else
      exit 1
    fi
  }
done

echo ">>> install YOLO-Master (no-deps)"
timeout 120 "$YOLO_BIN/pip" install --no-cache-dir --no-deps -e "$ROOT/third_party/YOLO-Master/"

echo ">>> verify"
"$YOLO_BIN/python" -c "
import torch
from ultralytics import YOLO
from pathlib import Path
root = Path('$ROOT')
for rel in ('weights/YOLO-Master-EsMoE-N.pt', 'weights/yolov5nu.pt'):
    w = root / rel
    if not w.exists() and rel.endswith('yolov5nu.pt'):
        import subprocess
        w.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            'wget', '-O', str(w),
            'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov5nu.pt',
        ], check=True)
    YOLO(str(w))
    print('OK', w)
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ultralytics OK')
"
