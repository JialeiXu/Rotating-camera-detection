from __future__ import annotations

import cv2
import numpy as np


def align_translation(
    ref_gray: np.ndarray,
    curr_gray: np.ndarray,
    align_scale: float = 0.25,
) -> np.ndarray:
    """相位相关估计平移量，将当前帧对齐到背景。"""
    height, width = ref_gray.shape
    if align_scale != 1.0:
        ref_small = cv2.resize(
            ref_gray, None, fx=align_scale, fy=align_scale, interpolation=cv2.INTER_AREA
        )
        curr_small = cv2.resize(
            curr_gray, None, fx=align_scale, fy=align_scale, interpolation=cv2.INTER_AREA
        )
    else:
        ref_small = ref_gray
        curr_small = curr_gray

    (dx, dy), _ = cv2.phaseCorrelate(
        ref_small.astype(np.float32),
        curr_small.astype(np.float32),
    )
    if align_scale != 1.0:
        dx /= align_scale
        dy /= align_scale

    warp = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        curr_gray,
        warp,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def prepare_aligned_pair(
    ref_gray: np.ndarray,
    curr_gray: np.ndarray,
    align_scale: float = 0.25,
    detect_scale: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """背景与当前帧配准后，缩放到检测分辨率，供光流计算。"""
    aligned = align_translation(ref_gray, curr_gray, align_scale)
    if detect_scale != 1.0:
        ref_detect = cv2.resize(
            ref_gray, None, fx=detect_scale, fy=detect_scale, interpolation=cv2.INTER_AREA
        )
        aligned_detect = cv2.resize(
            aligned, None, fx=detect_scale, fy=detect_scale, interpolation=cv2.INTER_AREA
        )
    else:
        ref_detect = ref_gray
        aligned_detect = aligned
    return ref_detect, aligned_detect
