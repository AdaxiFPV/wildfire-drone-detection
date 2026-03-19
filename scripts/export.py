#!/usr/bin/env python3
"""
Export YOLO model to ONNX and TensorRT formats for Jetson Nano deployment
"""

from ultralytics import YOLO

def main():
    # Load trained model
    model = YOLO("../models/wildfire/weights/best.pt")

    # Export to ONNX (for Jetson Nano)
    model.export(
        format="onnx",
        imgsz=640,
        simplify=True,
        opset=12,
    )

    print("Export complete: ../models/wildfire/weights/best.onnx")
    print("\nOn Jetson Nano, convert to TensorRT:")
    print("  trtexec --onnx=best.onnx --saveEngine=best.engine --fp16")

if __name__ == "__main__":
    main()
