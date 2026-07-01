from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rotating_camera_detection.dataset import list_frames


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def build_background_models(
    input_dir: Path,
    start_second: int,
    bg_seconds: int,
) -> dict[int, np.ndarray]:
    """按角度对背景秒内的灰度帧取中值，作为该角度的背景模板。"""
    frames = list_frames(input_dir)
    bg_end_second = start_second + bg_seconds - 1
    bg_frames: dict[int, list[np.ndarray]] = {}

    for frame in frames:
        if start_second <= frame.second <= bg_end_second:
            image = cv2.imread(str(frame.path))
            if image is None:
                raise RuntimeError(f"无法读取图片: {frame.path}")
            bg_frames.setdefault(frame.angle, []).append(_to_gray(image))

    if not bg_frames:
        raise RuntimeError(
            f"背景建模失败：秒 {start_second}~{bg_end_second} 没有找到任何图片"
        )

    background: dict[int, np.ndarray] = {}
    for angle, gray_frames in bg_frames.items():
        stacked = np.stack(gray_frames, axis=0)
        background[angle] = np.median(stacked, axis=0).astype(np.uint8)

    print(
        f"背景建模完成: 秒 {start_second}~{bg_end_second}, "
        f"角度数 {len(background)}, "
        f"每角度帧数 {min(len(v) for v in bg_frames.values())}~"
        f"{max(len(v) for v in bg_frames.values())}"
    )
    return background
