import os
import torch
from ultralytics import YOLO

BASE      = r"PATH_TO_DATA"
YAML_FILE = os.path.join(BASE, "bdd100k.yaml")

if __name__ == "__main__":
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {'GPU' if DEVICE == 0 else 'CPU'}")

    print(f"\n{'='*50}")
    print(f"  Training YOLOv12n")
    print(f"{'='*50}")

    model = YOLO("yolov12n.pt")
    model.train(
        data      = YAML_FILE,
        epochs    = 100,
        imgsz     = 640,
        batch     = 16,
        name      = "YOLOv12n",
        device    = DEVICE,
        patience  = 20,
        save      = True,
        exist_ok  = True,
        project   = os.path.join(BASE, "runs"),
        workers   = 0,
        cache     = True,
        optimizer = "AdamW",
        lr0       = 0.001,
    )
    print("YOLOv12n Training Complete! ✅")