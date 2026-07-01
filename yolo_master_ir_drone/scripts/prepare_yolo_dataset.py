#!/usr/bin/env python3
"""Convert Drone_sam3 IR COCO annotations to YOLO format (single class: drone).

Reads from Drone_sam3 finetune/data/ir (read-only), writes labels and image
symlinks into this project's data/ directory.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

# COCO category ids for 固定翼 and 多旋翼 (from Drone_sam3 prepare_data.py)
DRONE_CATEGORY_IDS = {1, 2}
MERGED_CLASS_ID = 0
MERGED_CLASS_NAME = "drone"


def coco_bbox_to_yolo(bbox: List[float], img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """Convert COCO xywh (pixels) to YOLO cx cy w h (normalized)."""
    x, y, w, h = bbox
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    return cx, cy, nw, nh


def _ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        dst.unlink()
    os.symlink(src.resolve(), dst)


def _rel_subpath(file_name: str) -> Path:
    """Strip leading train/val split prefix from COCO file_name."""
    rel = Path(file_name)
    if rel.parts and rel.parts[0] in {"train", "val"}:
        return Path(*rel.parts[1:])
    return rel


def convert_split(
    *,
    coco_json: Path,
    image_root: Path,
    out_image_dir: Path,
    out_label_dir: Path,
) -> Tuple[int, int]:
    with open(coco_json, encoding="utf-8") as f:
        coco = json.load(f)

    id_to_image = {img["id"]: img for img in coco["images"]}
    anns_by_image: Dict[int, List[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] not in DRONE_CATEGORY_IDS:
            continue
        anns_by_image[ann["image_id"]].append(ann)

    out_label_dir.mkdir(parents=True, exist_ok=True)
    out_image_dir.mkdir(parents=True, exist_ok=True)

    n_images = 0
    n_boxes = 0
    for image_id, anns in anns_by_image.items():
        img_info = id_to_image[image_id]
        rel_name = img_info["file_name"]
        rel_subpath = _rel_subpath(rel_name)
        src_img = image_root / rel_name
        if not src_img.exists():
            raise FileNotFoundError(f"Missing source image: {src_img}")

        dst_img = out_image_dir / rel_subpath
        _ensure_symlink(src_img, dst_img)

        img_w = int(img_info["width"])
        img_h = int(img_info["height"])
        lines: List[str] = []
        for ann in anns:
            cx, cy, nw, nh = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
            lines.append(f"{MERGED_CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            n_boxes += 1

        label_path = out_label_dir / rel_subpath.with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_images += 1

    return n_images, n_boxes


def write_dataset_yaml(config_path: Path, data_root: Path) -> None:
    cfg = {
        "path": str(data_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: MERGED_CLASS_NAME},
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    drone_sam3_root = repo_root.parent.parent / "Drone_sam3"

    ap = argparse.ArgumentParser(description="Prepare YOLO dataset from Drone_sam3 IR COCO.")
    ap.add_argument(
        "--coco-root",
        type=str,
        default=str(drone_sam3_root / "finetune" / "data" / "ir"),
        help="Read-only path to Drone_sam3 IR COCO dataset root",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(repo_root / "data"),
        help="Output directory for YOLO labels and image symlinks",
    )
    ap.add_argument(
        "--config",
        type=str,
        default=str(repo_root / "configs" / "drone_ir_1class.yaml"),
        help="Dataset YAML path to write/update",
    )
    ap.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing data/images and data/labels before conversion",
    )
    args = ap.parse_args()

    coco_root = Path(args.coco_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    config_path = Path(args.config).resolve()

    if args.clean:
        for sub in ("images", "labels"):
            target = out_dir / sub
            if target.exists():
                shutil.rmtree(target)

    ann_root = coco_root / "annotations"
    img_root = coco_root / "images"
    train_json = ann_root / "train.coco.json"
    val_json = ann_root / "val.coco.json"

    for p in (train_json, val_json, img_root):
        if not p.exists():
            raise FileNotFoundError(f"Required path not found: {p}")

    train_imgs, train_boxes = convert_split(
        coco_json=train_json,
        image_root=img_root,
        out_image_dir=out_dir / "images" / "train",
        out_label_dir=out_dir / "labels" / "train",
    )
    val_imgs, val_boxes = convert_split(
        coco_json=val_json,
        image_root=img_root,
        out_image_dir=out_dir / "images" / "val",
        out_label_dir=out_dir / "labels" / "val",
    )

    write_dataset_yaml(config_path, out_dir)

    print(f"Wrote dataset config: {config_path}")
    print(f"Train: {train_imgs} images, {train_boxes} boxes")
    print(f"Val:   {val_imgs} images, {val_boxes} boxes")
    print(f"Labels: {out_dir / 'labels'}")
    print(f"Images (symlinks): {out_dir / 'images'}")


if __name__ == "__main__":
    main()
