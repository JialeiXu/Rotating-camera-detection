#!/usr/bin/env python3
"""将 MP4 视频拆分为每一帧并保存为图片。"""

import argparse
from pathlib import Path

import cv2


def extract_frames(video_path: str, output_dir: str) -> None:
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.is_file():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"视频: {video_path}")
    print(f"分辨率: {width}x{height}")
    print(f"帧率: {fps:.3f} fps")
    print(f"总帧数: {total_frames}")
    print(f"输出目录: {output_dir}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_path = output_dir / f"frame_{frame_idx:06d}.jpg"
        if not cv2.imwrite(str(frame_path), frame):
            raise RuntimeError(f"保存帧失败: {frame_path}")

        frame_idx += 1
        if total_frames > 0 and frame_idx % 100 == 0:
            print(f"已保存 {frame_idx}/{total_frames} 帧...")

    cap.release()
    print(f"完成，共保存 {frame_idx} 帧")


def main() -> None:
    parser = argparse.ArgumentParser(description="将 MP4 视频拆分为每一帧并保存为图片")
    parser.add_argument("--video_path", default="data/raw_data/红外视频.mp4", help="输入 MP4 视频路径")
    parser.add_argument("--output_dir", default="data/红外视频_frames", help="输出图片文件夹路径")
    args = parser.parse_args()

    extract_frames(args.video_path, args.output_dir)


if __name__ == "__main__":
    main()
