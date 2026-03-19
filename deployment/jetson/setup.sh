#!/bin/bash
# Jetson Nano Setup Script
# Run this on Jetson Nano with JetPack 4.6

echo "=== Jetson Nano Wildfire Detection Setup ==="

# Update system
sudo apt update && sudo apt upgrade -y

# Install Python dependencies
sudo apt install -y python3-pip python3-dev
sudo pip3 install --upgrade pip

# Install PyTorch for Jetson (JetPack 4.6 compatible)
wget https://nvidia.box.com/shared/static/p57jwntv436lfrd78ov5d2odd7j5o9zp.whl -O torch-1.10.0-cp36-cp36m-linux_aarch64.whl
sudo pip3 install torch-1.10.0-cp36-cp36m-linux_aarch64.whl
sudo pip3 install torchvision

# Install YOLOv8 dependencies
sudo pip3 install ultralytics
sudo pip3 install onnx onnxruntime

# Install TensorRT (should be included in JetPack)
echo "TensorRT version: $(dpkg -l | grep tensorrt | head -1)"

# Create project directory
mkdir -p ~/wildfire-detection/{models,logs}

echo "=== Setup Complete ==="
echo "Copy your trained model to: ~/wildfire-detection/models/"
