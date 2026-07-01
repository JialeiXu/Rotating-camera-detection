#!/usr/bin/env bash
# Run inference with the dedicated yolo conda env.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${YOLO_PYTHON:-/home/xujl/software/anaconda3/envs/yolo/bin/python}"
exec "$PYTHON" "$ROOT/scripts/infer.py" "$@"
