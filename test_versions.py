from ultralytics import YOLO
import torch

def test_models():
    versions = ["yolov8n.pt", "yolov10n.pt", "yolo11n.pt", "yolo26n.pt"]
    for v in versions:
        try:
            print(f"Testing {v}...")
            model = YOLO(v)
            print(f"Successfully loaded {v}")
        except Exception as e:
            print(f"Failed to load {v}: {e}")

if __name__ == "__main__":
    test_models()
