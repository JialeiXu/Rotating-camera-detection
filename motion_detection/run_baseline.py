#!/usr/bin/env python3
"""Baseline 算法入口。

用法:
    python3 -m motion_detection.run_baseline
    python3 -m motion_detection.run_baseline --input_dir data/video_frames --output_dir data/output/motion_result
"""

from motion_detection.baseline import BASELINE_NAME, BASELINE_PARAMS, BASELINE_PATHS
from motion_detection.run import main


if __name__ == "__main__":
    print(f"运行 baseline: {BASELINE_NAME}")
    print(f"默认输入: {BASELINE_PATHS['input_dir']}")
    print(f"默认输出: {BASELINE_PATHS['output_dir']}")
    print(f"参数: {BASELINE_PARAMS}")
    main()
