# YOLOv8 Pedestrian Detection Web Demo

基于 YOLOv8n 的单类别行人检测项目，使用 CrowdHuman 数据集进行训练，并提供 Flask Web 页面用于上传图片和展示检测结果。项目适合展示计算机视觉、目标检测、数据集转换、模型训练和 Web Demo 能力。

## 功能亮点

- 使用 CrowdHuman 行人数据集进行训练和评估
- 将原始 ODGT 标注格式转换为 YOLO 标准格式
- 基于 Ultralytics YOLOv8n 进行迁移学习训练
- 支持图片上传、模型推理、检测框可视化和检测人数统计
- 保留训练指标、混淆矩阵、PR 曲线和预测效果图

## 训练结果

训练配置：YOLOv8n、SGD、混合精度训练、30 epochs、imgsz=640。

最终验证集结果：

- Precision: `0.84939`
- Recall: `0.69704`
- mAP50: `0.80891`
- mAP50-95: `0.49980`

关键结果图见 `assets/`：

- `results.png`
- `confusion_matrix.png`
- `BoxPR_curve.png`
- `val_batch0_pred.jpg`
- `val_batch1_pred.jpg`

## 项目结构

```text
.
├── src/
│   ├── shuju.py        # ODGT 转 YOLO 格式
│   ├── train.py        # 训练脚本
│   ├── train_fast.py   # 快速训练脚本
│   ├── people.py       # 图片/摄像头检测
│   └── web_detect.py   # Flask Web 检测页面
├── assets/             # 训练曲线、混淆矩阵、预测示例
├── weights/
│   └── best.pt         # 训练得到的轻量权重
├── crowdhuman.yaml     # 数据集配置示例
└── requirements.txt
```

## 快速开始

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 运行 Web Demo：

```bash
python src/web_detect.py
```

浏览器打开：

```text
http://127.0.0.1:5000
```

3. 命令行检测单张图片：

```bash
python src/people.py path/to/image.jpg
```

4. 摄像头检测：

```bash
python src/people.py camera
```

## 数据集说明

本仓库不包含 CrowdHuman 原始数据集。请自行下载数据集，并按以下结构组织：

```text
crowdhuman/
├── annotation_train.odgt
├── annotation_val.odgt
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

运行 `src/shuju.py` 可将 ODGT 标注转换为 YOLO 格式标签。

