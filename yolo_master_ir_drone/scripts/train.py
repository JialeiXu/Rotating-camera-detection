#!/usr/bin/env python3
"""Train YOLO-Master or YOLOv5 on IR drone single-class dataset."""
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
    resolve_pretrained,
    resolve_run_name,
)


def main() -> None:
    repo = repo_root()

    ap = argparse.ArgumentParser(description="Train IR drone detector (YOLO-Master or YOLOv5).")
    add_model_argument(ap)
    ap.add_argument(
        "--weights",
        type=str,
        default="",
        help="Pretrained checkpoint path (default: from configs/models.yaml)",
    )
    ap.add_argument(
        "--data",
        type=str,
        default=str(repo / "configs" / "drone_ir_1class.yaml"),
        help="Dataset YAML",
    )
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--project", type=str, default=str(repo / "runs"))
    ap.add_argument(
        "--name",
        type=str,
        default="",
        help="Run name (default: from configs/models.yaml)",
    )
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.weights:
        weights = Path(args.weights)
        if not weights.is_absolute():
            weights = (repo / weights).resolve()
    else:
        weights = resolve_pretrained(args.model)

    data = Path(args.data)
    if not weights.exists():
        raise FileNotFoundError(
            f"Missing weights: {weights}\n"
            "Run: bash scripts/setup_env.sh"
        )
    if not data.exists():
        raise FileNotFoundError(
            f"Missing dataset config: {data}\n"
            "Run: python scripts/prepare_yolo_dataset.py"
        )

    run_name = resolve_run_name(args.model, args.name or None)
    model = load_yolo(args.model, weights)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=run_name,
        patience=args.patience,
        workers=args.workers,
        mosaic=0.5,
        mixup=0.0,
    )


if __name__ == "__main__":
    main()
