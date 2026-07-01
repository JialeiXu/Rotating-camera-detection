# YOLO-Master / YOLOv5 红外无人机单类检测

使用 [YOLO-Master-EsMoE-N](https://github.com/Tencent/YOLO-Master) 或 Ultralytics **YOLOv5u**（`yolov5nu.pt`）对红外图像中的固定翼/多旋翼无人机进行单类检测训练。固定翼与多旋翼合并为 `drone` 一类。

数据来源：只读引用 `Drone_sam3/finetune/data/ir/`，不修改 Drone_sam3 项目及原始数据目录。

## 目录结构

```
yolo_master_ir_drone/
├── environment.yml                # Conda 环境定义（独立 env，不用 base）
├── configs/
│   ├── drone_ir_1class.yaml       # 数据集配置
│   └── models.yaml                # 模型注册表（快速切换后端）
├── scripts/
│   ├── setup_env.sh               # 一键创建 conda 环境
│   ├── prepare_yolo_dataset.py    # COCO → YOLO 格式
│   ├── model_registry.py          # 模型路径解析
│   ├── train.py                   # 训练（--model 切换）
│   ├── infer.py                   # 推理
│   ├── infer_sequence.py          # 序列推理 + MP4
│   ├── run_train_yolov5.sh        # YOLOv5 训练快捷入口
│   └── run_infer_test_yolov5.sh   # YOLOv5 测试集快捷入口
├── third_party/YOLO-Master/       # YOLO-Master 源码（同时支持 YOLOv5u）
├── weights/
│   ├── YOLO-Master-EsMoE-N.pt     # 默认预训练权重
│   └── yolov5nu.pt                # YOLOv5u 预训练权重
├── data/                          # 生成的 symlink + labels
└── runs/                          # 训练/推理输出
```

## 快速开始

### 1. 创建 Conda 环境（不要用 base）

```bash
cd yolo_master_ir_drone
conda env create -f environment.yml -n yolo   # 若已存在可跳过
conda activate yolo
bash scripts/install_deps.sh                  # 清华源分包安装，带超时
```

或一键：

```bash
bash scripts/setup_env.sh
conda activate yolo
```

### 2. 准备数据集

```bash
conda activate yolo
python scripts/prepare_yolo_dataset.py --clean
```

默认从 `../Drone_sam3/finetune/data/ir` 只读转换，输出到 `data/`。

### 3. 训练

```bash
conda activate yolo

# 默认：YOLO-Master-EsMoE-N（与改造前行为一致）
python scripts/train.py --device 0 --batch 8

# 切换 YOLOv5u
python scripts/train.py --model yolov5 --device 0 --batch 8
# 或
bash scripts/run_train_yolov5.sh --device 0 --batch 8
```

### 4. 推理

```bash
conda activate yolo

# YOLO-Master（自动解析 runs/ir_drone_1class/weights/best_fixed.pt）
python scripts/infer.py --source data/images/val/固定翼/3 --output runs/infer_val

# YOLOv5（自动解析 runs/ir_drone_yolov5/weights/best.pt）
python scripts/infer.py --model yolov5 --source data/images/val/固定翼/3 --output runs/infer_val_yolov5
```

### 5. 测试集序列推理

```bash
# YOLO-Master → runs/infer_test/
bash scripts/run_infer_test.sh

# YOLOv5 → runs/infer_test_yolov5/
bash scripts/run_infer_test_yolov5.sh
```

## 模型切换

通过 `--model` 参数在两种后端间切换，配置见 `configs/models.yaml`：

| 操作 | YOLO-Master（默认） | YOLOv5u |
|------|---------------------|---------|
| 训练 | `train.py` 或 `--model yolo_master` | `--model yolov5` |
| 推理 | `infer.py` 或 `--model yolo_master` | `--model yolov5` |
| 序列测试 | `run_infer_test.sh` | `run_infer_test_yolov5.sh` |
| 预训练权重 | `weights/YOLO-Master-EsMoE-N.pt` | `weights/yolov5nu.pt` |
| 训练输出 | `runs/ir_drone_1class/` | `runs/ir_drone_yolov5/` |
| 测试输出 | `runs/infer_test/` | `runs/infer_test_yolov5/` |

`--weights` 仍可手动指定任意 checkpoint，覆盖注册表默认路径。

## 类别说明

| 源 COCO category_id | 源类别 | YOLO class_id |
|---------------------|--------|---------------|
| 1 | 固定翼 | 0 (drone) |
| 2 | 多旋翼 | 0 (drone) |
| 3 | 气球 | 丢弃 |
