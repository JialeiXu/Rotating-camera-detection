#!/usr/bin/env python3
"""旋转相机无人机检测：平移配准 + 光流（实时版）。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from rotating_camera_detection.background import build_background_models
from rotating_camera_detection.config import DEFAULT_PARAMS, DEFAULT_PATHS
from rotating_camera_detection.dataset import detection_start_second, list_frames
from rotating_camera_detection.detector import RotatingCameraDetector


def build_meta(
    input_dir: Path,
    image_width: int,
    image_height: int,
    total_frames: int,
    skipped_frames: int,
    frames_with_targets: int,
    params: dict,
    total_time_sec: float | None = None,
    avg_time_ms_per_frame: float | None = None,
) -> dict:
    meta = {
        "algorithm": "rotating_camera_aligned_flow",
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

    params = {
        "start_second": args.start_second,
        "bg_seconds": args.bg_seconds,
        "flow_threshold": args.flow_threshold,
        "min_area": args.min_area,
        "max_area": args.max_area,
        "morph_kernel": args.morph_kernel,
        "blur_kernel": args.blur_kernel,
        "use_morph_open": args.use_morph_open,
        "global_motion_ratio": args.global_motion_ratio,
        "max_boxes_per_frame": args.max_boxes_per_frame,
        "align_scale": args.align_scale,
        "detect_scale": args.detect_scale,
    }
    detect_from_second = detection_start_second(args.start_second, args.bg_seconds)

    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"背景建模秒: {args.start_second}~{detect_from_second - 1}")
    print(f"检测起始秒: {detect_from_second}")
    print(f"参数: {params}")

    background = build_background_models(
        input_dir,
        start_second=args.start_second,
        bg_seconds=args.bg_seconds,
    )
    detector = RotatingCameraDetector(
        flow_threshold=args.flow_threshold,
        min_area=args.min_area,
        max_area=args.max_area,
        morph_kernel=args.morph_kernel,
        blur_kernel=args.blur_kernel,
        use_morph_open=args.use_morph_open,
        global_motion_ratio=args.global_motion_ratio,
        max_boxes_per_frame=args.max_boxes_per_frame,
        align_scale=args.align_scale,
        detect_scale=args.detect_scale,
    )

    frame_infos = list_frames(input_dir)
    if args.max_frames > 0:
        frame_infos = frame_infos[: args.max_frames]

    frames: list[dict] = []
    skipped_frames = 0
    frames_with_targets = 0
    image_width = 0
    image_height = 0
    total_time_sec = 0.0
    detect_time_sec = 0.0
    detect_calls = 0
    wall_start = time.perf_counter()

    for frame_id, frame_info in enumerate(frame_infos):
        frame_start = time.perf_counter()
        image = cv2.imread(str(frame_info.path))
        if image is None:
            raise RuntimeError(f"无法读取图片: {frame_info.path}")

        if frame_id == 0:
            image_height, image_width = image.shape[:2]

        if frame_info.second < detect_from_second:
            result_vis = image.copy()
            bboxes: list[dict] = []
            skipped = True
            skip_reason = "background_modeling"
            global_motion_ratio = None
            skipped_frames += 1
        elif frame_info.angle not in background:
            result_vis = image.copy()
            bboxes = []
            skipped = True
            skip_reason = "missing_background"
            global_motion_ratio = None
            skipped_frames += 1
        else:
            detect_start = time.perf_counter()
            detect_result = detector.detect(image, background[frame_info.angle])
            detect_time_sec += time.perf_counter() - detect_start
            detect_calls += 1
            result_vis = detect_result.vis_frame
            bboxes = detect_result.bboxes
            skipped = detect_result.skipped
            skip_reason = detect_result.skip_reason
            global_motion_ratio = detect_result.global_motion_ratio
            if skipped:
                skipped_frames += 1
            elif bboxes:
                frames_with_targets += 1

        frame_record: dict = {
            "frame_id": frame_id,
            "filename": frame_info.filename,
            "second": frame_info.second,
            "angle": frame_info.angle,
            "skipped": skipped,
            "skip_reason": skip_reason,
            "bboxes": bboxes,
        }
        if global_motion_ratio is not None:
            frame_record["global_motion_ratio"] = round(global_motion_ratio, 6)
        frames.append(frame_record)

        vis_path = vis_dir / frame_info.filename
        if not cv2.imwrite(str(vis_path), result_vis):
            raise RuntimeError(f"保存可视化图片失败: {vis_path}")

        total_time_sec += time.perf_counter() - frame_start

        if (frame_id + 1) % 500 == 0:
            print(f"已处理 {frame_id + 1}/{len(frame_infos)} 帧...")

    num_frames = len(frame_infos)
    avg_time_ms = (total_time_sec / num_frames * 1000) if num_frames > 0 else 0.0
    avg_detect_ms = (
        detect_time_sec / detect_calls * 1000 if detect_calls > 0 else 0.0
    )
    wall_time_sec = time.perf_counter() - wall_start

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
    meta["avg_detect_ms_per_frame"] = round(avg_detect_ms, 3)
    meta["target_fps"] = 30
    write_json(output_dir / "detections.json", meta, frames)

    sample_frames = [
        item["filename"]
        for item in frames
        if item["bboxes"] and not item["skipped"]
    ][:10]

    print("处理完成")
    print(f"跳过帧数: {skipped_frames}")
    print(f"有目标帧数: {frames_with_targets}")
    print(f"总耗时: {total_time_sec:.3f} s（墙钟时间: {wall_time_sec:.3f} s）")
    print(f"平均每帧用时: {avg_time_ms:.3f} ms")
    print(f"纯检测平均用时: {avg_detect_ms:.3f} ms（目标 <= 33 ms @ 30 FPS）")
    if sample_frames:
        print(f"有目标的示例帧: {', '.join(sample_frames)}")
    print(f"JSON: {output_dir / 'detections.json'}")
    print(f"可视化目录: {vis_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="旋转相机无人机检测（平移配准 + 光流）")
    parser.add_argument(
        "--input_dir",
        default=DEFAULT_PATHS["input_dir"],
        help="输入图片文件夹",
    )
    parser.add_argument(
        "--output_dir",
        default=DEFAULT_PATHS["output_dir"],
        help="输出目录",
    )
    parser.add_argument(
        "--start_second",
        type=int,
        default=DEFAULT_PARAMS["start_second"],
        help="数据起始秒",
    )
    parser.add_argument(
        "--bg_seconds",
        type=int,
        default=DEFAULT_PARAMS["bg_seconds"],
        help="背景建模秒数",
    )
    parser.add_argument(
        "--flow_threshold",
        type=float,
        default=DEFAULT_PARAMS["flow_threshold"],
        help="配准后光流幅值阈值",
    )
    parser.add_argument(
        "--min_area",
        type=int,
        default=DEFAULT_PARAMS["min_area"],
        help="最小目标面积（检测分辨率下）",
    )
    parser.add_argument(
        "--max_area",
        type=int,
        default=DEFAULT_PARAMS["max_area"],
        help="最大目标面积（原图分辨率下）",
    )
    parser.add_argument(
        "--morph_kernel",
        type=int,
        default=DEFAULT_PARAMS["morph_kernel"],
        help="形态学核大小",
    )
    parser.add_argument(
        "--blur_kernel",
        type=int,
        default=DEFAULT_PARAMS["blur_kernel"],
        help="光流计算前的高斯模糊核",
    )
    parser.add_argument(
        "--use_morph_open",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PARAMS["use_morph_open"],
        help="是否启用形态学开运算",
    )
    parser.add_argument(
        "--global_motion_ratio",
        type=float,
        default=DEFAULT_PARAMS["global_motion_ratio"],
        help="全局变化像素比例上限，超过则跳过该帧",
    )
    parser.add_argument(
        "--max_boxes_per_frame",
        type=int,
        default=DEFAULT_PARAMS["max_boxes_per_frame"],
        help="单帧最大检测框数",
    )
    parser.add_argument(
        "--align_scale",
        type=float,
        default=DEFAULT_PARAMS["align_scale"],
        help="平移配准使用的缩放比例",
    )
    parser.add_argument(
        "--detect_scale",
        type=float,
        default=DEFAULT_PARAMS["detect_scale"],
        help="光流检测使用的缩放比例",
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
