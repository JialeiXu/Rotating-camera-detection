#!/usr/bin/env bash
# Run sequence inference + video export on all IR test datasets.
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${YOLO_PYTHON:-/home/xujl/software/anaconda3/envs/yolo/bin/python}"
PROJECT_ROOT="$(cd "$ROOT/.." && pwd)"

MODEL="${MODEL:-yolo_master}"
CONF="${CONF:-0.3}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1 (supported: --model)" >&2
      exit 1
      ;;
  esac
done

if [[ "$MODEL" == "yolov5" ]]; then
  INFER_ROOT="runs/infer_test_yolov5"
else
  INFER_ROOT="runs/infer_test"
fi

run_one() {
  local rel_source="$1"
  local rel_output="$2"
  echo "========== [$MODEL] $rel_source =========="
  "$PYTHON" "$ROOT/scripts/infer_sequence.py" \
    --model "$MODEL" \
    --project-root "$PROJECT_ROOT" \
    --source "$rel_source" \
    --output "$rel_output" \
    --device 0 \
    --fps 25 \
    --conf "$CONF" \
    --top1 \
    --save-txt
}

run_one "data/test_data/固定翼/ir" "$INFER_ROOT/固定翼_ir"
run_one "data/test_data/固定翼/20260507" "$INFER_ROOT/固定翼_20260507"
run_one "data/test_data/多旋翼/ir" "$INFER_ROOT/多旋翼_ir"

echo "All test sequences finished (model=$MODEL, conf=$CONF, output=$INFER_ROOT)."
