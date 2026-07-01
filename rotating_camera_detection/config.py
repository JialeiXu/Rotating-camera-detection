"""旋转相机无人机检测默认配置。"""

DEFAULT_PARAMS = {
    "start_second": 4,
    "bg_seconds": 3,
    "flow_threshold": 2.0,
    "min_area": 8,
    "max_area": 2000,
    "morph_kernel": 3,
    "blur_kernel": 3,
    "use_morph_open": False,
    "global_motion_ratio": 0.02,
    "max_boxes_per_frame": 20,
    "align_scale": 0.25,
    "detect_scale": 0.25,
}

DEFAULT_PATHS = {
    "input_dir": "data/旋转相机/0",
    "output_dir": "data/output/rotating_camera_result",
}
