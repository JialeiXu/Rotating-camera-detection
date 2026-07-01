#!/usr/bin/env bash
# Run training with the dedicated yolo conda env (do NOT use base).
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${YOLO_PYTHON:-/home/xujl/software/anaconda3/envs/yolo/bin/python}"
exec "$PYTHON" "$ROOT/scripts/train.py" "$@"
