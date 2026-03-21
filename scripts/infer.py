#!/usr/bin/env python3
"""
YOLOv8 推理脚本
支持：图片 / 视频 / 摄像头实时检测
支持后端：PyTorch / TensorRT engine
"""

import argparse
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO


def run_inference(
    weights: str,
    source: str,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: str = "0",
    save: bool = True,
    show: bool = False,
):
    print(f"加载模型: {weights}")
    print(f"推理设备: {'GPU - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() and device != 'cpu' else 'CPU'}")
    print(f"置信度阈值: {conf}")

    model = YOLO(weights)

    results = model.predict(
        source=source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        save=save,
        show=show,
        stream=True,        # 流式处理，节省内存
        verbose=False,
    )

    fire_count = 0
    smoke_count = 0

    for i, result in enumerate(results):
        boxes = result.boxes
        if boxes is not None:
            for cls in boxes.cls:
                name = result.names[int(cls)]
                if name == "fire":
                    fire_count += 1
                elif name == "smoke":
                    smoke_count += 1

        if i % 100 == 0:
            print(f"已处理 {i} 帧...")

    print(f"\n✅ 推理完成")
    print(f"检测到火点: {fire_count} 次")
    print(f"检测到烟雾: {smoke_count} 次")
    if save:
        print(f"结果保存至: runs/predict/")


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 火点/烟雾检测推理")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/detect/fire_detection_gpu/weights/best.pt",
        help="模型权重路径（.pt / .engine）",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="输入源：图片路径 / 视频路径 / 0（摄像头）",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IOU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="推理图像尺寸")
    parser.add_argument("--device", type=str, default="0", help="设备：0=GPU, cpu=CPU")
    parser.add_argument("--no-save", action="store_true", help="不保存结果")
    parser.add_argument("--show", action="store_true", help="实时显示检测窗口")
    args = parser.parse_args()

    run_inference(
        weights=args.weights,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        save=not args.no_save,
        show=args.show,
    )


if __name__ == "__main__":
    main()
