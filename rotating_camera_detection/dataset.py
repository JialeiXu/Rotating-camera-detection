from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
FILENAME_PATTERN = re.compile(r"^search_(\d+)_(\d+)\.jpg$", re.IGNORECASE)


@dataclass(frozen=True)
class FrameInfo:
    path: Path
    filename: str
    second: int
    angle: int


def parse_filename(name: str) -> tuple[int, int]:
    match = FILENAME_PATTERN.match(name)
    if not match:
        raise ValueError(f"无法解析文件名: {name}")
    return int(match.group(1)), int(match.group(2))


def list_frames(input_dir: Path) -> list[FrameInfo]:
    files = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(f"输入目录中没有图片: {input_dir}")

    frames: list[FrameInfo] = []
    for path in files:
        second, angle = parse_filename(path.name)
        frames.append(
            FrameInfo(
                path=path,
                filename=path.name,
                second=second,
                angle=angle,
            )
        )

    return sorted(frames, key=lambda item: (item.second, item.angle))


def detection_start_second(start_second: int, bg_seconds: int) -> int:
    return start_second + bg_seconds
