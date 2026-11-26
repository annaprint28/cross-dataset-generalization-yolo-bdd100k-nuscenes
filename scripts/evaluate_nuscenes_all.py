from pathlib import Path
import csv
from ultralytics import YOLO

BASE = Path(r"PATH_TO_DATA")

DATA_YAML = BASE / "nuscenes_standard.yaml"
OUTPUT_DIR = BASE / "nuscenes_evaluation"

DEVICE = "cpu"

# YOLOv8n was already evaluated successfully.
# Its previously recorded result is included below.
results = [
    {
        "Model": "YOLOv8n",
        "Images": 972,
        "mAP50": 0.3683,
        "mAP50-95": 0.1408,
        "Precision": 0.6058,
        "Recall": 0.3369,
        "AP50_person": 0.3580,
        "AP50_car": 0.5170,
        "AP50_bus": 0.5050,
        "AP50_truck": 0.5020,
        "AP50_motorcycle": 0.2480,
        "AP50_bicycle": 0.0804,
    }
]

# Evaluate the remaining five models.
MODELS = [
    (
        "YOLOv8s",
        BASE / "runs.vs" / "YOLOv8s_100ep" / "weights" / "best.pt"
    ),
    (
        "YOLOv11n",
        BASE / "runs.vn" / "YOLOv11n" / "weights" / "best.pt"
    ),
    (
        "YOLOv11s",
        BASE / "runs.vs" / "YOLOv11s_100ep" / "weights" / "best.pt"
    ),
    (
        "YOLOv12n",
        BASE / "runs.vn" / "YOLOv12n" / "weights" / "best.pt"
    ),
    (
        "YOLOv12s",
        BASE / "runs.vs" / "YOLOv12s_100ep" / "weights" / "best.pt"
    ),
]

# The six classes shared by the BDD100K and nuScenes evaluations.
class_names = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
]

for model_name, model_path in MODELS:

    print("\n" + "=" * 70)
    print(f"EVALUATING: {model_name}")
    print("=" * 70)

    if not model_path.exists():
        print("ERROR: Model not found:")
        print(model_path)
        continue

    model = YOLO(str(model_path))

    metrics = model.val(
        data=str(DATA_YAML),
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.6,
        device=DEVICE,
        workers=0,
        plots=True,
        project=str(OUTPUT_DIR),
        name=model_name,
        exist_ok=True,
    )

    row = {
        "Model": model_name,
        "Images": 972,
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "Precision": float(metrics.box.mp),
        "Recall": float(metrics.box.mr),
    }

    # Map each AP value to its actual class ID.
    ap_by_class = {
        int(class_id): float(ap)
        for class_id, ap in zip(
            metrics.box.ap_class_index,
            metrics.box.ap50,
        )
    }

    # Record AP50 for each of the six shared classes.
    for class_id, class_name in enumerate(class_names):
        row[f"AP50_{class_name}"] = ap_by_class.get(class_id, 0.0)

    results.append(row)

    print("\nRESULT:")
    print(f"mAP50       : {row['mAP50']:.4f}")
    print(f"mAP50-95    : {row['mAP50-95']:.4f}")
    print(f"Precision   : {row['Precision']:.4f}")
    print(f"Recall      : {row['Recall']:.4f}")

# Save combined results.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT_DIR / "nuscenes_cross_dataset_results.csv"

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

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 70)
print("NUSCENES EVALUATION COMPLETE")
print("=" * 70)

print(
    f"{'Model':12s}"
    f"{'mAP50':>10s}"
    f"{'mAP50-95':>12s}"
    f"{'Precision':>12s}"
    f"{'Recall':>10s}"
)

print("-" * 70)

for row in results:
    print(
        f"{row['Model']:12s}"
        f"{row['mAP50']:10.4f}"
        f"{row['mAP50-95']:12.4f}"
        f"{row['Precision']:12.4f}"
        f"{row['Recall']:10.4f}"
    )

print("\nResults saved to:")
print(csv_path)