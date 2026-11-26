
import csv
from pathlib import Path

import torch
from ultralytics import YOLO

BASE = Path(r"PATH_TO_DATA")
ROOT = BASE / "multimodal_dataset"
OUT = BASE / "bdd_val_evaluation"

MODELS = {
    "YOLOv8n": BASE / r"runs.vn\YOLOv8n\weights\8n_best.pt",
    "YOLOv8s": BASE / r"runs.vs\YOLOv8s_100ep\weights\8s_best.pt",
    "YOLOv11n": BASE / r"runs.vn\YOLOv11n\weights\11n_best.pt",
    "YOLOv11s": BASE / r"runs.vs\YOLOv11s_100ep\weights\11s_best.pt",
    "YOLOv12n": BASE / r"runs.vn\YOLOv12n\weights\12n_best.pt",
    "YOLOv12s": BASE / r"runs.vs\YOLOv12s_100ep\weights\12s_best.pt",
}
CLASS_NAMES = ["person", "car", "bus", "truck", "motorcycle", "bicycle",
               "traffic light", "traffic sign"]
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def main():
    OUT.mkdir(exist_ok=True)
    yaml_path = BASE / "bdd100k_val_eval.yaml"
    yaml_path.write_text(
        f"path: {ROOT.as_posix()}\ntrain: train/images\nval: val/images\n\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)),
        encoding="utf-8",
    )
    n_images = len(list((ROOT / "val" / "images").glob("*.jpg")))
    print(f"Device: {DEVICE} | val images: {n_images}")

    rows = []
    for name, weights in MODELS.items():
        if not weights.is_file():
            raise FileNotFoundError(f"Missing weights for {name}: {weights}")
        print("=" * 60, f"\nEvaluating {name}\n", "=" * 60, sep="")
        m = YOLO(str(weights)).val(
            data=str(yaml_path), split="val", imgsz=640, batch=16,
            conf=0.001, iou=0.6, device=DEVICE, workers=0,
            project=str(OUT), name=name, exist_ok=True, plots=False, verbose=False,
        )
        ap50 = {int(c): float(a) for c, a in zip(m.box.ap_class_index, m.box.ap50)}
        row = {
            "Model": name, "Images": n_images,
            "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
            "Precision": float(m.box.mp), "Recall": float(m.box.mr),
        }
        for i, c in enumerate(CLASS_NAMES):
            row[f"AP50_{c}"] = ap50.get(i, "")
        row["SixClassMeanAP50"] = sum(ap50[i] for i in range(6)) / 6
        rows.append(row)
        print(f"{name}: mAP50={row['mAP50']:.4f} mAP50-95={row['mAP50-95']:.4f} "
              f"P={row['Precision']:.4f} R={row['Recall']:.4f} "
              f"six-class={row['SixClassMeanAP50']:.4f}", flush=True)

    csv_path = OUT / "bdd100k_val_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved:", csv_path)


if __name__ == "__main__":
    main()