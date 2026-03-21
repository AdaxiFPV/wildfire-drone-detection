# Wildfire Drone Detection

Forest and grassland fire detection system for UAV inspection using YOLO on NVIDIA Jetson Nano.

## Overview

This project implements a complete wildfire detection pipeline:

- **Training**: YOLOv8 model trained on fire/smoke datasets
- **Deployment**: Optimized for NVIDIA Jetson Nano with TensorRT
- **Integration**: PX4 flight controller via MAVLink

## Hardware

| Component | Model |
|-----------|-------|
| Training GPU | NVIDIA RTX 3060 (6GB) |
| Edge Device | NVIDIA Jetson Nano |
| UAV Platform | Holybro X500 |
| Flight Controller | PX4 |

## Project Structure

```
wildfire-drone-detection/
├── datasets/           # Training datasets (YOLO format)
├── models/             # Trained models (.pt, .onnx, .engine)
├── scripts/
│   ├── train.py        # Training script
│   ├── export.py       # Export to ONNX/TensorRT
│   └── detect.py       # Inference script
├── deployment/         # Jetson Nano deployment files
│   ├── jetson/         # Setup scripts for Jetson
│   └── mavlink/        # PX4 integration code
└── docs/               # Documentation
```

## Quick Start

### 1. Setup Training Environment (Windows + RTX 3060)

```bash
conda create -n fire python=3.10 -y
conda activate fire
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics
```

### 2. Prepare Dataset

Download fire detection datasets to `datasets/` directory.

### 3. Train Model

```bash
python scripts/train.py
```

### 4. Deploy to Jetson Nano

See [deployment/jetson/README.md](deployment/jetson/README.md)

## Dataset Sources

- [FLAME Dataset](https://github.com/ForestFireDetection/FLAME-Dataset)
- [Roboflow Fire Detection](https://universe.roboflow.com)
- [Kaggle Fire/Smoke Datasets](https://kaggle.com)

## License

MIT

## Author

AdaxiFPV
