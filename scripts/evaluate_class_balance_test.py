from pathlib import Path
import pandas as pd
from ultralytics import YOLO

# --------------------------------------------------
# PATHS
# --------------------------------------------------
BASE = Path(r"PATH_TO_DATA")
TEST_DIR = BASE / "multimodal_dataset" / "test"
IMAGE_DIR = TEST_DIR / "images"
LABEL_DIR = TEST_DIR / "labels"

RUNS_DIR = Path(r"D:\runs")
OUTPUT_DIR = BASE / "class_balance_test_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# FOUR TRAINED MODELS
# --------------------------------------------------
MODELS = {
    "No balancing": RUNS_DIR / "01_no_balance" / "weights" / "best.pt",
    "Oversampling only": RUNS_DIR / "02_oversampling" / "weights" / "best.pt",
    "Loss weighting only": (
        RUNS_DIR / "03_Class-weighted loss only" / "weights" / "best.pt"
    ),
    "Oversampling + loss weighting": (
        RUNS_DIR / "04_Oversampling + class-weighted loss" / "weights" / "best.pt"
    ),
}

# BDD100K's eight detection classes, in label-ID order
CLASS_NAMES = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]

# --------------------------------------------------
# VERIFY INPUTS
# --------------------------------------------------
assert IMAGE_DIR.is_dir(), f"Missing image directory: {IMAGE_DIR}"
assert LABEL_DIR.is_dir(), f"Missing label directory: {LABEL_DIR}"

missing = [str(p) for p in MODELS.values() if not p.is_file()]
if missing:
    raise FileNotFoundError("Missing model checkpoints:\n" + "\n".join(missing))

images = sorted(IMAGE_DIR.rglob("*.jpg"))
if not images:
    images = sorted(IMAGE_DIR.rglob("*.jpeg"))

print(f"Test images found: {len(images)}")
print("Models to evaluate:", len(MODELS))
print("Results will be saved to:", OUTPUT_DIR)

# --------------------------------------------------
# EVALUATE EACH MODEL
# --------------------------------------------------
summary_rows = []
class_rows = []

for model_name, weights_path in MODELS.items():
    print("\n" + "=" * 65)
    print("Evaluating:", model_name)
    print("Weights:", weights_path)
    print("=" * 65)

    model = YOLO(str(weights_path))

    metrics = model.val(
    data=str(BASE / "All_Python_Codes" / "bdd100k_test.yaml"),
    split="test",
        imgsz=640,
        batch=8,
        device="cpu",
        workers=0,
        conf=0.001,
        iou=0.6,
        plots=True,
        save_json=False,
        project=str(OUTPUT_DIR / "runs"),
        name=model_name.lower().replace(" ", "_").replace("+", "plus"),
        exist_ok=True,
        verbose=True,
    )

    box = metrics.box

    summary_rows.append({
        "model": model_name,
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
    })

    # Per-class AP50 and recall
    ap50_values = box.ap50
    recall_values = box.r

    for class_id, class_name in enumerate(CLASS_NAMES):
        class_rows.append({
            "model": model_name,
            "class_id": class_id,
            "class": class_name,
            "AP50": (
                float(ap50_values[class_id])
                if class_id < len(ap50_values) else None
            ),
            "recall": (
                float(recall_values[class_id])
                if class_id < len(recall_values) else None
            ),
        })

    print(f"mAP50:     {box.map50:.4f}")
    print(f"mAP50-95:  {box.map:.4f}")
    print(f"Precision: {box.mp:.4f}")
    print(f"Recall:    {box.mr:.4f}")

# --------------------------------------------------
# SAVE COMBINED RESULTS
# --------------------------------------------------
summary_df = pd.DataFrame(summary_rows)
class_df = pd.DataFrame(class_rows)

summary_csv = OUTPUT_DIR / "class_balance_overall_results.csv"
class_csv = OUTPUT_DIR / "class_balance_per_class_results.csv"

summary_df.to_csv(summary_csv, index=False)
class_df.to_csv(class_csv, index=False)

# Minority-class AP50 and recall comparison
minority_df = class_df[
    class_df["class"].isin(["bus", "motorcycle", "bicycle"])
].copy()

minority_csv = OUTPUT_DIR / "class_balance_minority_results.csv"
minority_df.to_csv(minority_csv, index=False)

print("\n" + "=" * 65)
print("EVALUATION COMPLETE")
print("=" * 65)
print("\nOverall results:")
print(summary_df.to_string(index=False))

print("\nMinority-class results:")
print(minority_df.to_string(index=False))

print("\nSaved files:")
print(summary_csv)
print(class_csv)
print(minority_csv)