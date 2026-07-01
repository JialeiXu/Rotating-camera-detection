"""Baseline 算法配置。"""

BASELINE_NAME = "frame_diff_baseline"

BASELINE_PARAMS = {
    "threshold": 12,
    "min_area": 4,
    "max_area": 1500,
    "frame_gap": 1,
    "morph_kernel": 3,
    "global_motion_ratio": 0.15,
    "cooldown_frames": 2,
    "border_margin": 10,
    "max_boxes_per_frame": 25,
    "blur_kernel": 5,
    "use_morph_open": True,
    "min_vis_size": 0,
}

BASELINE_PATHS = {
    "input_dir": "data/video_frames",
    "output_dir": "data/output/motion_result",
}
