#!/usr/bin/env python3
"""基于帧差法的运动目标检测：输入图片序列，输出 JSON 标注与可视化图片。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from motion_detection.baseline import BASELINE_NAME, BASELINE_PARAMS, BASELINE_PATHS
from motion_detection.detector import MotionDetector


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(input_dir: Path) -> list[Path]:
    files = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(f"输入目录中没有图片: {input_dir}")
    return sorted(files, key=lambda p: p.name)


def build_meta(
    input_dir: Path,
    image_width: int,
    image_height: int,
    total_frames: int,
    skipped_frames: int,
    frames_with_targets: int,
    params: dict,
    algorithm_baseline: str = BASELINE_NAME,
    total_time_sec: float | None = None,
    avg_time_ms_per_frame: float | None = None,
) -> dict:
    meta = {
        "algorithm_baseline": algorithm_baseline,
        "input_dir": str(input_dir),
        "image_width": image_width,
        "image_height": image_height,
        "total_frames": total_frames,
        "skipped_frames": skipped_frames,
        "frames_with_targets": frames_with_targets,
        "params": params,
    }
    if total_time_sec is not None:
        meta["total_time_sec"] = round(total_time_sec, 3)
    if avg_time_ms_per_frame is not None:
        meta["avg_time_ms_per_frame"] = round(avg_time_ms_per_frame, 3)
    return meta


def write_json(output_path: Path, meta: dict, frames: list[dict]) -> None:
    payload = {"meta": meta, "frames": frames}
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(input_dir)
    if args.max_frames > 0:
        image_paths = image_paths[: args.max_frames]

    params = {
        "threshold": args.threshold,
        "min_area": args.min_area,
        "max_area": args.max_area,
        "frame_gap": args.frame_gap,
        "morph_kernel": args.morph_kernel,
        "global_motion_ratio": args.global_motion_ratio,
        "cooldown_frames": args.cooldown_frames,
        "border_margin": args.border_margin,
        "max_boxes_per_frame": args.max_boxes_per_frame,
        "blur_kernel": args.blur_kernel,
        "use_morph_open": args.use_morph_open,
        "min_vis_size": args.min_vis_size,
    }
    detector = MotionDetector(**params)

    frames: list[dict] = []
    skipped_frames = 0
    frames_with_targets = 0
    image_width = 0
    image_height = 0

    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"算法 baseline: {BASELINE_NAME}")
    print(f"总帧数: {len(image_paths)}")
    print(f"参数: {params}")

    total_time_sec = 0.0
    start_time = time.perf_counter()

    for frame_id, image_path in enumerate(image_paths):
        frame_start = time.perf_counter()

        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"无法读取图片: {image_path}")

        if frame_id == 0:
            image_height, image_width = frame.shape[:2]

        result = detector.process_frame(frame)
        if result.skipped:
            skipped_frames += 1
        if result.bboxes:
            frames_with_targets += 1

        frames.append(
            {
                "frame_id": frame_id,
                "filename": image_path.name,
                "skipped": result.skipped,
                "skip_reason": result.skip_reason,
                "bboxes": result.bboxes,
            }
        )

        vis_path = vis_dir / image_path.name
        if not cv2.imwrite(str(vis_path), result.vis_frame):
            raise RuntimeError(f"保存可视化图片失败: {vis_path}")

        total_time_sec += time.perf_counter() - frame_start

        if (frame_id + 1) % 100 == 0:
            print(f"已处理 {frame_id + 1}/{len(image_paths)} 帧...")

        if (frame_id + 1) % 500 == 0:
            meta = build_meta(
                input_dir,
                image_width,
                image_height,
                len(image_paths),
                skipped_frames,
                frames_with_targets,
                params,
            )
            write_json(output_dir / "detections.checkpoint.json", meta, frames)

    num_frames = len(image_paths)
    avg_time_ms = (total_time_sec / num_frames * 1000) if num_frames > 0 else 0.0
    wall_time_sec = time.perf_counter() - start_time

    meta = build_meta(
        input_dir,
        image_width,
        image_height,
        num_frames,
        skipped_frames,
        frames_with_targets,
        params,
        total_time_sec=total_time_sec,
        avg_time_ms_per_frame=avg_time_ms,
    )
    write_json(output_dir / "detections.json", meta, frames)

    sample_frames = [
        f["filename"]
        for f in frames
        if f["bboxes"] and 0 < len(f["bboxes"]) <= 5
    ][:10]

    print("处理完成")
    print(f"跳过帧数: {skipped_frames}")
    print(f"有目标帧数: {frames_with_targets}")
    print(f"总耗时: {total_time_sec:.3f} s（墙钟时间: {wall_time_sec:.3f} s）")
    print(f"平均每帧用时: {avg_time_ms:.3f} ms")
    if sample_frames:
        print(f"有少量目标的示例帧: {', '.join(sample_frames)}")
    else:
        print("未检测到目标，可尝试降低 --threshold 或 --min_area")
    print(f"JSON: {output_dir / 'detections.json'}")
    print(f"可视化目录: {vis_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于帧差法的运动目标检测")
    parser.add_argument(
        "--input_dir", default=BASELINE_PATHS["input_dir"], help="输入图片文件夹"
    )
    parser.add_argument(
        "--output_dir", default=BASELINE_PATHS["output_dir"], help="输出目录"
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=BASELINE_PARAMS["threshold"],
        help="帧差二值化阈值",
    )
    parser.add_argument(
        "--min_area",
        type=int,
        default=BASELINE_PARAMS["min_area"],
        help="最小目标面积（像素）",
    )
    parser.add_argument(
        "--max_area",
        type=int,
        default=BASELINE_PARAMS["max_area"],
        help="最大目标面积（像素）",
    )
    parser.add_argument(
        "--frame_gap",
        type=int,
        default=BASELINE_PARAMS["frame_gap"],
        help="帧间隔",
    )
    parser.add_argument(
        "--morph_kernel",
        type=int,
        default=BASELINE_PARAMS["morph_kernel"],
        help="形态学核大小",
    )
    parser.add_argument(
        "--blur_kernel",
        type=int,
        default=BASELINE_PARAMS["blur_kernel"],
        help="高斯模糊核",
    )
    parser.add_argument(
        "--use_morph_open",
        action=argparse.BooleanOptionalAction,
        default=BASELINE_PARAMS["use_morph_open"],
        help="是否启用形态学开运算",
    )
    parser.add_argument(
        "--min_vis_size",
        type=int,
        default=BASELINE_PARAMS["min_vis_size"],
        help="可视化最小框尺寸，0 表示直接画真实框",
    )
    parser.add_argument(
        "--global_motion_ratio",
        type=float,
        default=BASELINE_PARAMS["global_motion_ratio"],
        help="全局运动像素占比上限，超过则跳过检测",
    )
    parser.add_argument(
        "--cooldown_frames",
        type=int,
        default=BASELINE_PARAMS["cooldown_frames"],
        help="相机全局运动跳过后冷却帧数",
    )
    parser.add_argument(
        "--border_margin",
        type=int,
        default=BASELINE_PARAMS["border_margin"],
        help="忽略靠近画面边缘的检测框（像素）",
    )
    parser.add_argument(
        "--max_boxes_per_frame",
        type=int,
        default=BASELINE_PARAMS["max_boxes_per_frame"],
        help="单帧检测框过多时视为不稳定运动并跳过",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="限制处理帧数，0 表示全部",
    )
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
