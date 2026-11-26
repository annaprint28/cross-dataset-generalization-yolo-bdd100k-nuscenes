import os
import torch
from ultralytics import YOLO

BASE      = r"PATH_TO_DATA"
YAML_FILE = os.path.join(BASE, "bdd100k.yaml")

if __name__ == "__main__":
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {'GPU' if DEVICE == 0 else 'CPU'}")

    EPOCHS   = 100
    IMG_SIZE = 640
    BATCH    = 16

    print(f"\n{'='*50}")
    print(f"  Training YOLOv8n")
    print(f"{'='*50}")

    model = YOLO("yolov8n.pt")
    model = YOLO("yolov8n.pt")
model.train(
    data      = YAML_FILE,
    epochs    = EPOCHS,
    imgsz     = IMG_SIZE,
    batch     = BATCH,
    name      = "YOLOv8n",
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
print("YOLOv8n Training Complete! ✅")