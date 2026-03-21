#!/usr/bin/env python3
"""
YOLOv8 模型导出脚本
支持导出格式：ONNX / TensorRT (FP16/INT8) / PyTorch TorchScript
目标平台：
  - 训练机：NVIDIA RTX 3060 (TensorRT 推理加速)
  - 部署机：Jetson Nano (TensorRT engine)
"""

import os
import argparse
import torch
from ultralytics import YOLO


def export_onnx(model, output_dir):
    """导出 ONNX 格式（通用，可在 Jetson Nano 上转 TensorRT）"""
    print("\n[1/3] 导出 ONNX...")
    path = model.export(
        format="onnx",
        imgsz=640,
        simplify=True,
        opset=12,
        dynamic=False,
    )
    print(f"✅ ONNX 导出完成: {path}")
    return path


def export_torchscript(model, output_dir):
    """导出 TorchScript 格式（PyTorch 原生推理）"""
    print("\n[2/3] 导出 TorchScript...")
    path = model.export(
        format="torchscript",
        imgsz=640,
        optimize=False,
    )
    print(f"✅ TorchScript 导出完成: {path}")
    return path


def export_tensorrt(model, precision="fp16"):
    """
    导出 TensorRT engine（需要本机安装 TensorRT）
    precision: 'fp32' | 'fp16' | 'int8'
    RTX 3060 推荐使用 fp16，速度提升 2-3x，精度损失极小
    """
    print(f"\n[3/3] 导出 TensorRT ({precision.upper()})...")

    if not torch.cuda.is_available():
        print("⚠️  未检测到 CUDA，跳过 TensorRT 导出")
        print("   请在安装了 NVIDIA GPU 的机器上运行此步骤")
        return None

    try:
        kwargs = dict(
            format="engine",
            imgsz=640,
            device=0,
            workspace=4,       # 最大显存使用 4GB（RTX 3060 安全值）
            verbose=False,
        )
        if precision == "fp16":
            kwargs["half"] = True
        elif precision == "int8":
            kwargs["int8"] = True
            # INT8 需要校准数据集，精度损失较大，一般不推荐
            print("⚠️  INT8 量化需要校准数据，精度可能下降，建议使用 fp16")

        path = model.export(**kwargs)
        print(f"✅ TensorRT engine 导出完成: {path}")
        print(f"   推理速度预计提升: FP16 约 2-3x，相比 PyTorch CPU 约 10-20x")
        return path

    except Exception as e:
        print(f"❌ TensorRT 导出失败: {e}")
        print("   请确认已安装 TensorRT: pip install tensorrt")
        return None


def benchmark(model_path, device=0):
    """对比不同格式的推理速度"""
    print("\n" + "=" * 50)
    print("推理速度基准测试")
    print("=" * 50)
    try:
        from ultralytics.utils.benchmarks import benchmark as yolo_benchmark
        yolo_benchmark(model=model_path, data="datasets/data.yaml", imgsz=640, half=True, device=device)
    except Exception as e:
        print(f"基准测试失败: {e}")


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 模型导出工具")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/detect/fire_detection_gpu/weights/best.pt",
        help="训练好的模型权重路径",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="fp16",
        choices=["fp32", "fp16", "int8"],
        help="TensorRT 精度 (推荐 fp16)",
    )
    parser.add_argument(
        "--skip-trt",
        action="store_true",
        help="跳过 TensorRT 导出（无 GPU 环境时使用）",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="导出后运行速度基准测试",
    )
    args = parser.parse_args()

    if not os.path.exists(args.weights):
        print(f"❌ 模型文件不存在: {args.weights}")
        print("   请先运行 train.py 完成训练")
        return

    print("=" * 50)
    print(f"加载模型: {args.weights}")
    print("=" * 50)
    model = YOLO(args.weights)

    output_dir = os.path.dirname(args.weights)

    # 导出三种格式
    export_onnx(model, output_dir)
    export_torchscript(model, output_dir)

    if not args.skip_trt:
        export_tensorrt(model, precision=args.precision)
    else:
        print("\n[3/3] 跳过 TensorRT 导出")

    print("\n" + "=" * 50)
    print("✅ 所有导出完成！")
    print("=" * 50)
    print("\n部署说明:")
    print("  RTX 3060 推理:  使用 .engine 文件 (TensorRT FP16)")
    print("  Jetson Nano:    使用 .onnx 文件，在 Jetson 上转 TensorRT:")
    print("    trtexec --onnx=best.onnx --saveEngine=best.engine --fp16")
    print("  通用 PyTorch:   使用 .torchscript 文件")

    if args.benchmark and torch.cuda.is_available():
        benchmark(args.weights)


if __name__ == "__main__":
    main()
