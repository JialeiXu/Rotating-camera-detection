#!/usr/bin/env python3
"""Run YOLO-Master or YOLOv5 on an image sequence, save visualizations, and export MP4."""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_registry import add_model_argument, repo_root, resolve_inference_weights  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def natural_sort_key(path: Path) -> list:
    parts = re.split(r"(\d+)", path.name)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def list_images(source: Path) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image type: {source}")
        return [source]

    images = [
        path
        for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not images:
        raise FileNotFoundError(f"No images found in: {source}")
    return sorted(images, key=natural_sort_key)


def sanitize_name(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", name).strip("_")


def keep_top1_box(result):
    """Keep only the highest-confidence detection for visualization and export."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    best_idx = int(boxes.conf.argmax().item())
    return boxes[best_idx : best_idx + 1]


def write_video(frames_dir: Path, video_path: Path, fps: float) -> int:
    frame_paths = list_images(frames_dir)
    writer = None
    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise RuntimeError(f"Failed to read frame: {frame_path}")
        if writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open video writer: {video_path}")
        writer.write(frame)
    if writer is not None:
        writer.release()
    return len(frame_paths)


def run_sequence(
    *,
    weights: Path,
    source: Path,
    output: Path,
    conf: float,
    imgsz: int,
    device: str,
    fps: float,
    max_frames: int | None,
    save_txt: bool,
    top1: bool,
) -> dict:
    from ultralytics import YOLO

    images = list_images(source)
    if max_frames is not None:
        images = images[:max_frames]

    frames_dir = output / "frames"
    labels_dir = output / "labels"
    frames_dir.mkdir(parents=True, exist_ok=True)
    if save_txt:
        labels_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    summary_rows: list[dict] = []

    for index, image_path in enumerate(images):
        results = model.predict(
            source=str(image_path),
            conf=conf,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        result = results[0]
        boxes = result.boxes
        if top1 and boxes is not None and len(boxes):
            boxes = keep_top1_box(result)
            result.boxes = boxes

        annotated = result.plot()
        frame_out = frames_dir / image_path.name
        if not cv2.imwrite(str(frame_out), annotated):
            raise RuntimeError(f"Failed to save visualization: {frame_out}")

        num_det = 0 if boxes is None else len(boxes)
        max_score = 0.0
        if boxes is not None and len(boxes):
            max_score = float(boxes.conf.max().item())

        if save_txt and boxes is not None and len(boxes):
            label_path = labels_dir / f"{image_path.stem}.txt"
            with label_path.open("w", encoding="utf-8") as handle:
                for box in boxes:
                    cls_id = int(box.cls.item())
                    score = float(box.conf.item())
                    x, y, w, h = box.xywhn[0].tolist()
                    handle.write(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {score:.6f}\n")

        summary_rows.append(
            {
                "frame_index": index,
                "frame_name": image_path.name,
                "num_detections": num_det,
                "max_confidence": f"{max_score:.4f}",
            }
        )

        if (index + 1) % 100 == 0 or index + 1 == len(images):
            print(f"[{source.name}] {index + 1}/{len(images)} frames processed")

    video_path = output / "predict.mp4"
    frame_count = write_video(frames_dir, video_path, fps)

    summary_path = output / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame_index", "frame_name", "num_detections", "max_confidence"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    detected_frames = sum(1 for row in summary_rows if int(row["num_detections"]) > 0)
    return {
        "source": str(source),
        "frames": frame_count,
        "detected_frames": detected_frames,
        "frames_dir": str(frames_dir),
        "video_path": str(video_path),
        "summary_path": str(summary_path),
    }


def main() -> None:
    repo = repo_root()
    project_root = repo.parent

    ap = argparse.ArgumentParser(
        description="Infer on image sequence, save visualizations, and build MP4 video."
    )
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
        required=True,
        help="Directory containing ordered image frames",
    )
    ap.add_argument(
        "--output",
        type=str,
        default="",
        help="Output directory (default: runs/infer_sequence/<source_name>)",
    )
    ap.add_argument(
        "--project-root",
        type=str,
        default=str(project_root),
        help="Project root for resolving relative data paths",
    )
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--fps", type=float, default=25.0, help="Output video frame rate")
    ap.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Process only the first N frames (for smoke test)",
    )
    ap.add_argument("--save-txt", action="store_true", help="Save YOLO txt predictions")
    ap.add_argument(
        "--top1",
        action="store_true",
        help="Keep only the highest-confidence detection per frame",
    )
    args = ap.parse_args()

    project_root = Path(args.project_root)
    weights = resolve_inference_weights(
        args.model,
        args.weights or None,
        args.name or None,
    )
    source = Path(args.source)
    if not source.is_absolute():
        source = (project_root / source).resolve()

    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = (repo / output).resolve()
    else:
        output = repo / "runs" / "infer_sequence" / sanitize_name(source.name)

    stats = run_sequence(
        weights=weights,
        source=source,
        output=output,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        fps=args.fps,
        max_frames=args.max_frames,
        save_txt=args.save_txt,
        top1=args.top1,
    )

    print(f"Model: {args.model}")
    print(f"Weights: {weights}")
    print(f"Source: {stats['source']}")
    print(f"Frames: {stats['frames']} (detected in {stats['detected_frames']} frames)")
    print(f"Visualizations: {stats['frames_dir']}")
    print(f"Video: {stats['video_path']}")
    print(f"Summary: {stats['summary_path']}")


if __name__ == "__main__":
    main()
