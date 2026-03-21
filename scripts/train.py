#!/usr/bin/env python3
"""
YOLOv8 GPU-accelerated training script for wildfire/smoke detection
Optimized for: NVIDIA RTX 3060 (6GB VRAM) + CUDA + PyTorch AMP
"""

import os
import torch
from ultralytics import YOLO


def check_env():
    """检查 CUDA 环境"""
    print("=" * 50)
    print("环境检查")
    print("=" * 50)
    print(f"PyTorch 版本:     {torch.__version__}")
    print(f"CUDA 可用:        {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本:        {torch.version.cuda}")
        print(f"GPU 型号:         {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"显存大小:         {vram:.1f} GB")
        print(f"cuDNN 版本:       {torch.backends.cudnn.version()}")
    else:
        print("⚠️  未检测到 CUDA，将使用 CPU 训练（速度很慢）")
    print("=" * 50)


def main():
    check_env()

    device = 0 if torch.cuda.is_available() else "cpu"

    # RTX 3060 6GB 显存优化参数
    # batch=16 约占用 4-5GB 显存，安全范围内
    # AMP (自动混合精度) 可节省约 40% 显存并加速训练
    TRAIN_CONFIG = dict(
        data="datasets/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,           # RTX 3060 6GB 推荐值，OOM 时改为 8
        device=device,
        workers=8,          # 数据加载线程数
        amp=True,           # 自动混合精度 (FP16)，加速 + 省显存
        cache=True,         # 缓存图片到内存，加速 IO
        optimizer="AdamW",  # AdamW 收敛更稳定
        lr0=0.001,          # AdamW 推荐初始学习率
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        patience=20,        # 早停：20 epoch 无提升则停止
        save_period=10,     # 每 10 epoch 保存一次
        project="runs/detect",
        name="fire_detection_gpu",
        exist_ok=True,
        plots=True,         # 生成训练曲线图
        verbose=True,
    )

    print("\n开始训练...")
    print(f"设备: {'GPU - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Batch size: {TRAIN_CONFIG['batch']}")
    print(f"AMP (混合精度): {TRAIN_CONFIG['amp']}")
    print(f"Epochs: {TRAIN_CONFIG['epochs']}")
    print("=" * 50)

    model = YOLO("yolov8n.pt")
    results = model.train(**TRAIN_CONFIG)

    print("\n✅ 训练完成！")
    print(f"最佳模型: runs/detect/fire_detection_gpu/weights/best.pt")
    print(f"最终模型: runs/detect/fire_detection_gpu/weights/last.pt")

    return results


if __name__ == "__main__":
    main()
