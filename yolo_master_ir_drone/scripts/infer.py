#!/usr/bin/env python3
"""Run inference on IR images or video (YOLO-Master or YOLOv5)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_registry import (  # noqa: E402
    add_model_argument,
    load_yolo,
    repo_root,
    resolve_inference_weights,
)


def main() -> None:
    repo = repo_root()

    ap = argparse.ArgumentParser(description="Infer with trained IR drone model.")
    add_model_argument(ap)
    ap.add_argument(
        "--weights",
        type=str,
        default="",
        help="Trained checkpoint (.pt); default: best weights for --model",
    )
    ap.add_argument(
        "--name",
        type=str,
        default="",
        help="Training run name when resolving default weights",
    )
    ap.add_argument(
        "--source",
        type=str,
        default=str(repo / "data" / "images" / "val"),
        help="Image dir, single image, or video path",
    )
    ap.add_argument(
        "--output",
        type=str,
        default="",
        help="Output directory for visualizations",
    )
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--save-txt", action="store_true", help="Save YOLO-format txt predictions")
    ap.add_argument("--export-onnx", action="store_true", help="Export model to ONNX after loading")
    args = ap.parse_args()

    weights = resolve_inference_weights(
        args.model,
        args.weights or None,
        args.name or None,
    )

    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = (repo / output).resolve()
    else:
        suffix = "_yolov5" if args.model == "yolov5" else ""
        output = repo / "runs" / f"infer_val{suffix}"

    model = load_yolo(args.model, weights)

    if args.export_onnx:
        export_path = model.export(format="onnx", imgsz=args.imgsz, half=False)
        print(f"Exported ONNX: {export_path}")

    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        project=str(output),
        name="predict",
        exist_ok=True,
    )

    print(f"Saved predictions to: {output / 'predict'}")
    print(f"Processed {len(results)} batch(es)")


if __name__ == "__main__":
    main()
