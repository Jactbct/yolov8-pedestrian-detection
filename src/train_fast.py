from ultralytics import YOLO
from ultralytics.utils import checks
checks.check_latest_pypi_version = lambda: None  # 跳过 pip 更新检查

if __name__ == '__main__':
    model = YOLO("yolov8n.pt")  # nano 模型，最快

    model.train(
        data="crowdhuman.yaml",
        epochs=30,
        imgsz=640,
        batch=16,       # RTX 4060 8GB，16 是安全值，跑得动可以改 32
        workers=0,      # Windows 多进程慢，单线程反而稳定
        cache=False,    # RAM 不够 22GB，disk 不够 84GB，关闭缓存
        amp=True,       # 混合精度，必开
        device=0,
        optimizer="SGD",  # SGD 比 AdamW 快
        lr0=0.01,
        lrf=0.01,
        mosaic=1.0,
        close_mosaic=10,  # 最后 10 epoch 关掉 mosaic 稳定收敛
        name="crowdhuman_fast",
    )
