
from pathlib import Path
from ultralytics import YOLO
import csv

# ============================================================
# BDD100K TEST SET EVALUATION
# ============================================================

BASE = Path(r"PATH_TO_DATA")

DATA_YAML = BASE / "bdd100k_test.yaml"
PROJECT = BASE / "bdd_test_evaluation"

MODELS = {
    "YOLOv8n": BASE / r"runs.vn\YOLOv8n\weights\best.pt",
    "YOLOv8s": BASE / r"runs.vs\YOLOv8s_100ep\weights\best.pt",
    "YOLOv11n": BASE / r"runs.vn\YOLOv11n\weights\best.pt",
    "YOLOv11s": BASE / r"runs.vs\YOLOv11s_100ep\weights\best.pt",
    "YOLOv12n": BASE / r"runs.vn\YOLOv12n\weights\best.pt",
    "YOLOv12s": BASE / r"runs.vs\YOLOv12s_100ep\weights\best.pt",
}

CLASS_NAMES = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
]

# ============================================================
# CREATE TEST YAML
# ============================================================

yaml_text = f"""path: {BASE / 'multimodal_dataset'}
train: train/images
val: test/images

names:
  0: person
  1: car
  2: bus
  3: truck
  4: motorcycle
  5: bicycle
  6: traffic light
  7: traffic sign
"""

DATA_YAML.write_text(yaml_text, encoding="utf-8")

print("=" * 60)
print("BDD100K TEST SET EVALUATION")
print("=" * 60)
print(f"Dataset YAML : {DATA_YAML}")
print(f"Output folder: {PROJECT}")
print()

# ============================================================
# EVALUATE MODELS
# ============================================================

results = []

for name, model_path in MODELS.items():

    print("=" * 60)
    print(f"EVALUATING: {name}")
    print("=" * 60)
    print(f"Model: {model_path}")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found for {name}: {model_path}"
        )

    model = YOLO(str(model_path))

    metrics = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.6,
        device="cpu",
        workers=0,
        project=str(PROJECT),
        name=name,
        plots=True,
        verbose=True,
    )

    # Overall metrics
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    # Per-class AP50 and the actual class IDs represented
    ap50 = metrics.box.ap50
    ap_class_index = metrics.box.ap_class_index

    ap_by_class = {
        int(class_id): float(ap)
        for class_id, ap in zip(ap_class_index, ap50)
    }

    row = {
        "Model": name,
        "Images": 19997,
        "mAP50": map50,
        "mAP50-95": map5095,
        "Precision": precision,
        "Recall": recall,
    }

    # Save AP50 for the six classes shared with nuScenes.
    # If a class has no valid AP entry, record it as blank rather
    # than incorrectly treating an unavailable value as zero.
    for class_id, class_name in enumerate(CLASS_NAMES):
        row[f"AP50_{class_name}"] = ap_by_class.get(class_id, "")

    results.append(row)

    print()
    print(f"{name} RESULTS")
    print(f"mAP50      : {map50:.4f}")
    print(f"mAP50-95   : {map5095:.4f}")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")

    print("Shared-class AP50:")
    for class_name in CLASS_NAMES:
        value = row[f"AP50_{class_name}"]
        if value == "":
            print(f"  {class_name:12s}: unavailable")
        else:
            print(f"  {class_name:12s}: {value:.4f}")

# ============================================================
# SAVE RESULTS
# ============================================================

PROJECT.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = PROJECT / "bdd100k_test_results.csv"

fieldnames = [
    "Model",
    "Images",
    "mAP50",
    "mAP50-95",
    "Precision",
    "Recall",
    "AP50_person",
    "AP50_car",
    "AP50_bus",
    "AP50_truck",
    "AP50_motorcycle",
    "AP50_bicycle",
]

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print()
print("=" * 60)
print("BDD100K TEST EVALUATION COMPLETE")
print("=" * 60)
print(f"Results saved to:")
print(OUTPUT_CSV)
print()

for row in results:
    print(
        f"{row['Model']:10s} "
        f"mAP50={row['mAP50']:.4f}  "
        f"mAP50-95={row['mAP50-95']:.4f}  "
        f"P={row['Precision']:.4f}  "
        f"R={row['Recall']:.4f}"
    )
