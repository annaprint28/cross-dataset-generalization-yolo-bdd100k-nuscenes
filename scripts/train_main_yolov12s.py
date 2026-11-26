import os
import torch
from ultralytics import YOLO
 
BASE = r"PATH_TO_DATA"
YAML_FILE = os.path.join(BASE, "bdd100k.yaml")
DEVICE = 0 if torch.cuda.is_available() else "cpu"
 
def main():
    print("=" * 60)
    print(f"Using Device : {'GPU (CUDA)' if DEVICE == 0 else 'CPU'}")
    if DEVICE == 0:
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
        print(f"VRAM         : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 60)
 
    model = YOLO("yolo12s.pt")
 
    model.train(
        data=YAML_FILE,
        epochs=100,
        imgsz=640,
        batch=16,
        device=DEVICE,
        project=os.path.join(BASE, "runs"),
        name="YOLOv12s_100ep",
        exist_ok=True,
        patience=20,
        save=True,
        cache=False,
        workers=8,
        verbose=True,
    )
 
    print("\n" + "=" * 60)
    print("YOLOv12s (100 epochs) Training Complete!")
    print("=" * 60)
    print("\nBest model saved at:")
    print(os.path.join(BASE, "runs", "YOLOv12s_100ep", "weights", "best.pt"))
 
if __name__ == "__main__":
    main()
 