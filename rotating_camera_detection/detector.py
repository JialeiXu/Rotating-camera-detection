from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rotating_camera_detection.alignment import prepare_aligned_pair
from rotating_camera_detection.config import DEFAULT_PARAMS


@dataclass
class FrameResult:
    bboxes: list[dict]
    skipped: bool
    skip_reason: str | None
    vis_frame: np.ndarray
    global_motion_ratio: float | None = None


class RotatingCameraDetector:
    def __init__(
        self,
        flow_threshold: float = DEFAULT_PARAMS["flow_threshold"],
        min_area: int = DEFAULT_PARAMS["min_area"],
        max_area: int = DEFAULT_PARAMS["max_area"],
        morph_kernel: int = DEFAULT_PARAMS["morph_kernel"],
        blur_kernel: int = DEFAULT_PARAMS["blur_kernel"],
        use_morph_open: bool = DEFAULT_PARAMS["use_morph_open"],
        global_motion_ratio: float = DEFAULT_PARAMS["global_motion_ratio"],
        max_boxes_per_frame: int = DEFAULT_PARAMS["max_boxes_per_frame"],
        align_scale: float = DEFAULT_PARAMS["align_scale"],
        detect_scale: float = DEFAULT_PARAMS["detect_scale"],
    ) -> None:
        if morph_kernel < 1 or morph_kernel % 2 == 0:
            raise ValueError("morph_kernel 必须为正奇数")
        if blur_kernel < 1 or blur_kernel % 2 == 0:
            raise ValueError("blur_kernel 必须为正奇数")
        if not 0 < align_scale <= 1.0:
            raise ValueError("align_scale 必须在 (0, 1] 范围内")
        if not 0 < detect_scale <= 1.0:
            raise ValueError("detect_scale 必须在 (0, 1] 范围内")

        self.flow_threshold = flow_threshold
        self.min_area = min_area
        self.max_area = max_area
        self.blur_kernel = blur_kernel
        self.use_morph_open = use_morph_open
        self.global_motion_ratio = global_motion_ratio
        self.max_boxes_per_frame = max_boxes_per_frame
        self.align_scale = align_scale
        self.detect_scale = detect_scale
        self._bbox_scale = 1.0 / detect_scale
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel)
        )

    def _preprocess(self, gray: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)

    def _compute_flow_magnitude(
        self, ref_gray: np.ndarray, aligned_gray: np.ndarray
    ) -> np.ndarray:
        ref_gray = self._preprocess(ref_gray)
        aligned_gray = self._preprocess(aligned_gray)
        flow = cv2.calcOpticalFlowFarneback(
            ref_gray,
            aligned_gray,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=11,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return magnitude

    def _scale_bbox(self, bbox: dict) -> dict:
        scale = self._bbox_scale
        if scale == 1.0:
            return bbox
        x = int(bbox["x"] * scale)
        y = int(bbox["y"] * scale)
        w = int(bbox["w"] * scale)
        h = int(bbox["h"] * scale)
        return {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "cx": int(x + w / 2),
            "cy": int(y + h / 2),
        }

    def _detect_bboxes(
        self, magnitude: np.ndarray
    ) -> tuple[list[dict], np.ndarray]:
        motion = (magnitude > self.flow_threshold).astype(np.uint8) * 255
        if self.use_morph_open:
            motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, self._morph_kernel)
        motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, self._morph_kernel)

        contours, _ = cv2.findContours(
            motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        max_area = self.max_area * (self.detect_scale ** 2)
        candidates: list[tuple[float, dict]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            bbox = self._scale_bbox(
                {
                    "x": int(x),
                    "y": int(y),
                    "w": int(w),
                    "h": int(h),
                    "cx": int(x + w / 2),
                    "cy": int(y + h / 2),
                }
            )
            candidates.append((area, bbox))

        candidates.sort(key=lambda item: item[0], reverse=True)
        bboxes = [bbox for _, bbox in candidates[: self.max_boxes_per_frame]]
        return bboxes, motion

    def _draw_visualization(
        self,
        frame: np.ndarray,
        bboxes: list[dict],
        motion_mask: np.ndarray,
        magnitude: np.ndarray,
    ) -> np.ndarray:
        vis = frame.copy()
        heatmap = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(
            np.uint8
        )
        if self.detect_scale != 1.0:
            heatmap = cv2.resize(
                heatmap,
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            motion_mask = cv2.resize(
                motion_mask,
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        vis = cv2.addWeighted(vis, 0.75, heatmap_color, 0.25, 0)

        color_mask = np.zeros_like(vis)
        color_mask[:, :, 1] = motion_mask
        vis = cv2.addWeighted(vis, 1.0, color_mask, 0.35, 0)

        for idx, bbox in enumerate(bboxes, start=1):
            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(
                vis,
                str(idx),
                (x, max(y - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        return vis

    def detect(self, curr_bgr: np.ndarray, bg_gray: np.ndarray) -> FrameResult:
        vis = curr_bgr.copy()
        if curr_bgr.ndim == 2:
            curr_gray = curr_bgr
        else:
            curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

        ref_detect, aligned_detect = prepare_aligned_pair(
            bg_gray,
            curr_gray,
            align_scale=self.align_scale,
            detect_scale=self.detect_scale,
        )
        magnitude = self._compute_flow_magnitude(ref_detect, aligned_detect)
        motion_ratio = float((magnitude > self.flow_threshold).mean())

        if motion_ratio > self.global_motion_ratio:
            return FrameResult(
                bboxes=[],
                skipped=True,
                skip_reason="high_global_motion",
                vis_frame=vis,
                global_motion_ratio=motion_ratio,
            )

        bboxes, motion_mask = self._detect_bboxes(magnitude)
        if bboxes:
            vis = self._draw_visualization(curr_bgr, bboxes, motion_mask, magnitude)

        return FrameResult(
            bboxes=bboxes,
            skipped=False,
            skip_reason=None,
            vis_frame=vis,
            global_motion_ratio=motion_ratio,
        )
