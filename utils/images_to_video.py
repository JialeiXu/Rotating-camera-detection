#!/usr/bin/env python3
"""将文件夹中的图片按文件名顺序合成为 MP4 视频。"""

import argparse
from pathlib import Path

import cv2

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


def images_to_video(input_dir: str, output_path: str, fps: float = 25.0) -> None:
    input_dir = Path(input_dir)
    output_path = Path(output_path)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    image_paths = list_images(input_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    first_frame = cv2.imread(str(image_paths[0]))
    if first_frame is None:
        raise RuntimeError(f"无法读取图片: {image_paths[0]}")

    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频文件: {output_path}")

    print(f"输入目录: {input_dir}")
    print(f"输出视频: {output_path}")
    print(f"分辨率: {width}x{height}")
    print(f"帧率: {fps} fps")
    print(f"总帧数: {len(image_paths)}")

    for frame_idx, image_path in enumerate(image_paths):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"无法读取图片: {image_path}")
        if frame.shape[0] != height or frame.shape[1] != width:
            frame = cv2.resize(frame, (width, height))

        writer.write(frame)

        if (frame_idx + 1) % 100 == 0:
            print(f"已写入 {frame_idx + 1}/{len(image_paths)} 帧...")

    writer.release()
    print(f"完成，共写入 {len(image_paths)} 帧")


def main() -> None:
    parser = argparse.ArgumentParser(description="将图片序列合成为 MP4 视频")
    parser.add_argument("--input_dir", required=True, help="输入图片文件夹")
    parser.add_argument("--output_path", required=True, help="输出 MP4 视频路径")
    parser.add_argument("--fps", type=float, default=25.0, help="输出视频帧率")
    args = parser.parse_args()

    images_to_video(args.input_dir, args.output_path, args.fps)


if __name__ == "__main__":
    main()
