#!/usr/bin/env python3
"""
Real-time fire detection on Jetson Nano
Captures from camera, runs inference, logs detections
"""

import cv2
import torch
import time
import json
from datetime import datetime
from pathlib import Path

# Use TensorRT optimized model if available, else ONNX
MODEL_PATH = Path.home() / "wildfire-detection/models/best.engine"
if not MODEL_PATH.exists():
    MODEL_PATH = Path.home() / "wildfire-detection/models/best.onnx"

LOG_PATH = Path.home() / "wildfire-detection/logs/detections.jsonl"

class FireDetector:
    def __init__(self, model_path, camera_id=0):
        self.model = self.load_model(model_path)
        self.camera = cv2.VideoCapture(camera_id)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def load_model(self, path):
        from ultralytics import YOLO
        return YOLO(str(path))

    def detect(self, frame):
        results = self.model(frame, verbose=False)
        detections = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()

                detections.append({
                    "class": self.model.names[cls],
                    "confidence": conf,
                    "bbox": xyxy
                })

        return detections

    def log_detection(self, detections, frame_path=None):
        with open(LOG_PATH, "a") as f:
            entry = {
                "timestamp": datetime.now().isoformat(),
                "detections": detections,
                "frame": str(frame_path) if frame_path else None
            }
            f.write(json.dumps(entry) + "\n")

    def run(self):
        print(f"Starting detection with model: {MODEL_PATH}")
        print("Press 'q' to quit")

        while True:
            ret, frame = self.camera.read()
            if not ret:
                break

            detections = self.detect(frame)

            if detections:
                print(f"[{datetime.now().isoformat()}] Detected: {len(detections)} objects")
                self.log_detection(detections)

                # Draw detections
                for d in detections:
                    x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"{d['class']} {d['confidence']:.2f}",
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            cv2.imshow("Fire Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = FireDetector(MODEL_PATH)
    detector.run()
