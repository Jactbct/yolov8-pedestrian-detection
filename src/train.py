from ultralytics import YOLO
from ultralytics.utils import checks
import os
import torch

checks.check_latest_pypi_version = lambda: None  # 跳过 pip 更新检查

WEIGHT_FILE = "yolov8n.pt"

def train():
    # 1. 检查设备
    if torch.cuda.is_available():
        device = 0
        print(f"Using device: cuda:0 - {torch.cuda.get_device_name(0)}")
    else:
        device = 'cpu'
        print(f"Using device: {device}")

    # 2. 加载模型
    if not os.path.exists(WEIGHT_FILE):
        raise FileNotFoundError(f"Weight file not found: {WEIGHT_FILE}")
    model = YOLO(WEIGHT_FILE)

    # 3. 数据配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_yaml = os.path.abspath(os.path.join(script_dir, "..", "crowdhuman.yaml"))
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Data config not found: {data_yaml}")
    print(f"Using data config: {data_yaml}")

    # 4. 训练
    _ = model.train(
        data=data_yaml,
        epochs=30,
        imgsz=480,
        batch=24,
        cache=False,        # RAM 不够，关闭缓存
        device=device,
        workers=0,          # Windows 安全设置
        amp=True,           # 混合精度加速
        optimizer="SGD",    # SGD 比 AdamW 快
        lr0=0.01,
        lrf=0.01,
        patience=20,        # 早停
        close_mosaic=10,
        name='crowdhuman_fast',
        verbose=True,
    )

    print("Training complete!")

if __name__ == "__main__":
    train()
