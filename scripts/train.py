#!/usr/bin/env python3
"""
YOLOv8 training script for wildfire detection
"""

from ultralytics import YOLO
import torch

def main():
    # Check GPU
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load YOLOv8s model (good balance for Jetson Nano)
    model = YOLO("yolov8s.pt")

    # Train
    results = model.train(
        data="../datasets/fire.yaml",  # Dataset config
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,  # GPU
        project="../models",
        name="wildfire",
        exist_ok=True,
    )

    print(f"Training complete. Best model: ../models/wildfire/weights/best.pt")

if __name__ == "__main__":
    main()
