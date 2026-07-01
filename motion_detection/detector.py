from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from motion_detection.baseline import BASELINE_PARAMS


@dataclass
class FrameResult:
    bboxes: list[dict]
    skipped: bool
    skip_reason: str | None
    vis_frame: np.ndarray


class MotionDetector:
    def __init__(
        self,
        threshold: int = BASELINE_PARAMS["threshold"],
        min_area: int = BASELINE_PARAMS["min_area"],
        max_area: int = BASELINE_PARAMS["max_area"],
        morph_kernel: int = BASELINE_PARAMS["morph_kernel"],
        frame_gap: int = BASELINE_PARAMS["frame_gap"],
        global_motion_ratio: float = BASELINE_PARAMS["global_motion_ratio"],
        cooldown_frames: int = BASELINE_PARAMS["cooldown_frames"],
        border_margin: int = BASELINE_PARAMS["border_margin"],
        max_boxes_per_frame: int = BASELINE_PARAMS["max_boxes_per_frame"],
        blur_kernel: int = BASELINE_PARAMS["blur_kernel"],
        use_morph_open: bool = BASELINE_PARAMS["use_morph_open"],
        min_vis_size: int = BASELINE_PARAMS["min_vis_size"],
    ) -> None:
        if frame_gap < 1:
            raise ValueError("frame_gap 必须 >= 1")
        if morph_kernel < 1 or morph_kernel % 2 == 0:
            raise ValueError("morph_kernel 必须为正奇数")
        if blur_kernel < 1 or blur_kernel % 2 == 0:
            raise ValueError("blur_kernel 必须为正奇数")

        self.threshold = threshold
        self.min_area = min_area
        self.max_area = max_area
        self.frame_gap = frame_gap
        self.global_motion_ratio = global_motion_ratio
        self.cooldown_frames = cooldown_frames
        self.border_margin = border_margin
        self.max_boxes_per_frame = max_boxes_per_frame
        self.blur_kernel = blur_kernel
        self.use_morph_open = use_morph_open
        self.min_vis_size = min_vis_size

        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel)
        )

        self._gray_buffer: deque[np.ndarray] = deque(maxlen=frame_gap)
        self._cooldown_remaining = 0

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            gray = frame
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)

    def _compute_motion_ratio(self, diff: np.ndarray) -> float:
        return float(np.count_nonzero(diff > self.threshold)) / diff.size

    def _is_border_bbox(self, x: int, y: int, w: int, h: int, width: int, height: int) -> bool:
        margin = self.border_margin
        return (
            x <= margin
            or y <= margin
            or x + w >= width - margin
            or y + h >= height - margin
        )

    def _detect_bboxes(self, diff: np.ndarray) -> tuple[list[dict], np.ndarray]:
        _, binary = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        if self.use_morph_open:
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._morph_kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._morph_kernel)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        height, width = diff.shape
        bboxes: list[dict] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if self._is_border_bbox(x, y, w, h, width, height):
                continue
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            bboxes.append(
                {
                    "x": int(x),
                    "y": int(y),
                    "w": int(w),
                    "h": int(h),
                    "cx": cx,
                    "cy": cy,
                }
            )

        return bboxes, binary

    def _draw_target_marker(
        self, vis: np.ndarray, x: int, y: int, w: int, h: int, cx: int, cy: int, label: str
    ) -> None:
        if self.min_vis_size <= 0 or max(w, h) >= self.min_vis_size:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(
                vis,
                label,
                (x, max(y - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
            return

        half = self.min_vis_size // 2
        x1 = max(cx - half, 0)
        y1 = max(cy - half, 0)
        x2 = min(cx + half, vis.shape[1] - 1)
        y2 = min(cy + half, vis.shape[0] - 1)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 1)
        cv2.drawMarker(
            vis, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA
        )
        cv2.circle(vis, (cx, cy), 4, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            label,
            (cx + 6, max(cy - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def _draw_visualization(
        self, frame: np.ndarray, bboxes: list[dict], binary_mask: np.ndarray
    ) -> np.ndarray:
        vis = frame.copy()
        color_mask = np.zeros_like(vis)
        color_mask[:, :, 1] = binary_mask
        vis = cv2.addWeighted(vis, 1.0, color_mask, 0.4, 0)

        for idx, bbox in enumerate(bboxes, start=1):
            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
            cx, cy = bbox["cx"], bbox["cy"]
            self._draw_target_marker(vis, x, y, w, h, cx, cy, str(idx))
        return vis

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        vis = frame.copy()
        gray = self._preprocess(frame)

        if len(self._gray_buffer) < self.frame_gap:
            self._gray_buffer.append(gray)
            return FrameResult(bboxes=[], skipped=False, skip_reason=None, vis_frame=vis)

        ref_gray = self._gray_buffer[0]
        diff = cv2.absdiff(gray, ref_gray)
        motion_ratio = self._compute_motion_ratio(diff)

        if motion_ratio > self.global_motion_ratio:
            self._gray_buffer.append(gray)
            self._cooldown_remaining = self.cooldown_frames
            return FrameResult(
                bboxes=[],
                skipped=True,
                skip_reason="global_motion",
                vis_frame=vis,
            )

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            self._gray_buffer.append(gray)
            return FrameResult(
                bboxes=[],
                skipped=True,
                skip_reason="cooldown_after_global_motion",
                vis_frame=vis,
            )

        bboxes, binary = self._detect_bboxes(diff)
        self._gray_buffer.append(gray)

        if len(bboxes) > self.max_boxes_per_frame:
            return FrameResult(
                bboxes=[],
                skipped=True,
                skip_reason="unstable_motion",
                vis_frame=vis,
            )

        if bboxes:
            vis = self._draw_visualization(frame, bboxes, binary)

        return FrameResult(bboxes=bboxes, skipped=False, skip_reason=None, vis_frame=vis)
