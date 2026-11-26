"""Evaluate the six YOLO models on the BDD100K validation split (Kaggle, GPU).

Dataset attached: bdd-eval2 (val images in images/images/, val labels in labels/labels/, six *_best.pt).
The val files are first copied to a flat images/ + labels/ layout, because Ultralytics derives each label
path by replacing '/images/' with '/labels/' in the image path.
Evaluation: imgsz 640, batch 16, conf 0.001, NMS IoU 0.6.
Requires: pip install -U ultralytics
Output: /kaggle/working/bdd_val_evaluation/bdd100k_val_results.csv
"""
import csv, shutil
from pathlib import Path

import torch
from ultralytics import YOLO

hits = list(Path("/kaggle/input").rglob("8n_best.pt"))
assert hits, "8n_best.pt not found under /kaggle/input"
SRC = hits[0].parent
print("Dataset root:", SRC)

# ---- build a clean val copy: /kaggle/working/bdd_val/{images,labels} ----
VAL = Path("/kaggle/working/bdd_val")
(VAL / "images").mkdir(parents=True, exist_ok=True)
(VAL / "labels").mkdir(parents=True, exist_ok=True)

imgs = sorted((SRC / "images").rglob("*.jpg"))
lbls = {p.stem: p for p in (SRC / "labels").rglob("*.txt")}
print("example image path:", imgs[0])
print("example label path:", next(iter(lbls.values())))

n_img = n_lbl = 0
for p in imgs:
    shutil.copy2(p, VAL / "images" / p.name)
    n_img += 1
    if p.stem in lbls:
        shutil.copy2(lbls[p.stem], VAL / "labels" / (p.stem + ".txt"))
        n_lbl += 1
print(f"Copied {n_img} images, {n_lbl} matching labels "
      f"({n_img - n_lbl} images without a label file)")

OUT = Path("/kaggle/working/bdd_val_evaluation")
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "YOLOv8n": SRC / "8n_best.pt",
    "YOLOv8s": SRC / "8s_best.pt",
    "YOLOv11n": SRC / "11n_best.pt",
    "YOLOv11s": SRC / "11s_best.pt",
    "YOLOv12n": SRC / "12n_best.pt",
    "YOLOv12s": SRC / "12s_best.pt",
}
CLASS_NAMES = ["person", "car", "bus", "truck", "motorcycle", "bicycle",
               "traffic light", "traffic sign"]
DEVICE = 0 if torch.cuda.is_available() else "cpu"

yaml_path = Path("/kaggle/working/bdd100k_val_eval.yaml")
yaml_path.write_text(
    f"path: {VAL.as_posix()}\ntrain: images\nval: images\n\nnames:\n"
    + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)),
    encoding="utf-8",
)

rows = []
for name, weights in MODELS.items():
    print("=" * 60, f"\nEvaluating {name}\n", "=" * 60, sep="")
    m = YOLO(str(weights)).val(
        data=str(yaml_path), split="val", imgsz=640, batch=16,
        conf=0.001, iou=0.6, device=DEVICE, workers=2,
        project=str(OUT), name=name, exist_ok=True, plots=False, verbose=False,
    )
    ap50 = {int(c): float(a) for c, a in zip(m.box.ap_class_index, m.box.ap50)}
    row = {
        "Model": name, "Images": n_img,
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
