from pathlib import Path
import shutil
import zipfile
import json
import csv
import random
import os

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT = Path("/kaggle/input/dann-project")
WORK = Path("/kaggle/working/class_balance_ablation")

# Clean COCO-pretrained YOLOv8n
BASE_MODEL = PROJECT / "yolov8n.pt"

# ZIP files uploaded to Kaggle dataset
IMAGES_ZIP = PROJECT / "images.zip"
LABELS_ZIP = PROJECT / "labels.zip"

# BDD100K classes
CLASS_NAMES = {
    0: "person",
    1: "car",
    2: "bus",
    3: "truck",
    4: "motorcycle",
    5: "bicycle",
    6: "traffic light",
    7: "traffic sign",
}

NUM_CLASSES = 8

# Minority classes
RARE_CLASSES = {2, 4, 5}   # bus, motorcycle, bicycle

# Class weights
# Original requested weighting:
# person 1, car 1, bus 2, truck 1,
# motorcycle 3, bicycle 3, traffic light 1, traffic sign 1
RAW_CLASS_WEIGHTS = torch.tensor(
    [1, 1, 2, 1, 3, 3, 1, 1],
    dtype=torch.float32
)

# Normalize so mean weight = 1
CLASS_WEIGHTS = RAW_CLASS_WEIGHTS / RAW_CLASS_WEIGHTS.mean()

# Training
EPOCHS = 30
IMAGE_SIZE = 640
BATCH_SIZE = 16
WORKERS = 2

DEVICE = 0 if torch.cuda.is_available() else "cpu"

SEED = 42


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 70)
print("CLASS-BALANCING ABLATION")
print("=" * 70)

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: CUDA unavailable. Training will use CPU.")

print(f"Device: {DEVICE}")
print(f"Epochs: {EPOCHS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Workers: {WORKERS}")
print(f"Image size: {IMAGE_SIZE}")
print(f"Class weights: {CLASS_WEIGHTS.tolist()}")

WORK.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. CHECK BASE MODEL
# ============================================================

if not BASE_MODEL.exists():
    raise FileNotFoundError(
        f"Clean yolov8n.pt not found:\n{BASE_MODEL}\n\n"
        "Upload yolov8n.pt to the private dann-project Kaggle dataset."
    )

print(f"\nBase model found: {BASE_MODEL}")


# ============================================================
# 4. EXTRACT DATASET
# ============================================================

EXTRACT_ROOT = WORK / "dataset"

if not EXTRACT_ROOT.exists():
    EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)


def extract_zip(zip_path, destination):
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP not found: {zip_path}")

    print(f"\nExtracting: {zip_path.name}")

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(destination)

    print("Extraction complete.")


# Extract only if necessary
if IMAGES_ZIP.exists():
    images_marker = EXTRACT_ROOT / ".images_extracted"

    if not images_marker.exists():
        extract_zip(IMAGES_ZIP, EXTRACT_ROOT)
        images_marker.touch()

if LABELS_ZIP.exists():
    labels_marker = EXTRACT_ROOT / ".labels_extracted"

    if not labels_marker.exists():
        extract_zip(LABELS_ZIP, EXTRACT_ROOT)
        labels_marker.touch()


# ============================================================
# 5. FIND BDD TRAIN / VAL DIRECTORIES
# ============================================================

def find_directory(root, name):
    matches = []

    for p in root.rglob(name):
        if p.is_dir():
            matches.append(p)

    return matches


def find_images_directory(root, split):
    candidates = []

    for p in root.rglob("images"):
        if p.is_dir() and split.lower() in str(p).lower():
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"Could not automatically find {split}/images inside {root}"
        )

    return candidates[0]


def find_labels_directory(root, split):
    candidates = []

    for p in root.rglob("labels"):
        if p.is_dir() and split.lower() in str(p).lower():
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"Could not automatically find {split}/labels inside {root}"
        )

    return candidates[0]


TRAIN_IMAGES = find_images_directory(EXTRACT_ROOT, "train")
TRAIN_LABELS = find_labels_directory(EXTRACT_ROOT, "train")

VAL_IMAGES = find_images_directory(EXTRACT_ROOT, "val")

print("\nDetected dataset:")
print(f"Train images : {TRAIN_IMAGES}")
print(f"Train labels : {TRAIN_LABELS}")
print(f"Val images   : {VAL_IMAGES}")


# ============================================================
# 6. VERIFY TRAIN DATA
# ============================================================

train_images = list(TRAIN_IMAGES.glob("*.jpg"))

if len(train_images) == 0:
    train_images = list(TRAIN_IMAGES.rglob("*.jpg"))

if len(train_images) == 0:
    raise RuntimeError("No training JPG images found.")

print(f"\nTraining images found: {len(train_images):,}")


# ============================================================
# 7. CREATE OVERSAMPLED DATASET
# ============================================================

OVERSAMPLED_ROOT = WORK / "oversampled_train"
OVERSAMPLED_IMAGES = OVERSAMPLED_ROOT / "images"
OVERSAMPLED_LABELS = OVERSAMPLED_ROOT / "labels"


def label_contains_rare_class(label_file):

    if not label_file.exists():
        return False

    with open(label_file, "r") as f:
        for line in f:

            parts = line.strip().split()

            if not parts:
                continue

            try:
                cls = int(parts[0])
            except ValueError:
                continue

            if cls in RARE_CLASSES:
                return True

    return False


def create_oversampled_dataset():

    if OVERSAMPLED_ROOT.exists():
        print("\nOversampled dataset already exists.")
        return

    print("\nCreating oversampled training dataset...")

    OVERSAMPLED_IMAGES.mkdir(parents=True, exist_ok=True)
    OVERSAMPLED_LABELS.mkdir(parents=True, exist_ok=True)

    original_count = 0
    duplicate_count = 0
    rare_image_count = 0

    for image_path in train_images:

        label_path = TRAIN_LABELS / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        # ----------------------------------------------------
        # Copy original
        # ----------------------------------------------------

        shutil.copy2(
            image_path,
            OVERSAMPLED_IMAGES / image_path.name
        )

        shutil.copy2(
            label_path,
            OVERSAMPLED_LABELS / label_path.name
        )

        original_count += 1

        # ----------------------------------------------------
        # Four additional copies for images containing
        # minority classes
        # ----------------------------------------------------

        if label_contains_rare_class(label_path):

            rare_image_count += 1

            for copy_number in range(1, 5):

                new_image_name = (
                    f"{image_path.stem}_rare{copy_number}"
                    f"{image_path.suffix}"
                )

                new_label_name = (
                    f"{label_path.stem}_rare{copy_number}.txt"
                )

                shutil.copy2(
                    image_path,
                    OVERSAMPLED_IMAGES / new_image_name
                )

                shutil.copy2(
                    label_path,
                    OVERSAMPLED_LABELS / new_label_name
                )

                duplicate_count += 1

    print("\nOversampling complete.")
    print(f"Original images       : {original_count:,}")
    print(f"Rare-class images     : {rare_image_count:,}")
    print(f"Additional duplicates : {duplicate_count:,}")
    print(
        f"Total oversampled     : "
        f"{original_count + duplicate_count:,}"
    )


create_oversampled_dataset()


# ============================================================
# 8. CREATE YAML
# ============================================================

def create_yaml(train_dir, yaml_path):

    yaml_content = f"""
path: /
train: {train_dir.as_posix()}
val: {VAL_IMAGES.as_posix()}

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

    with open(yaml_path, "w") as f:
        f.write(yaml_content.strip())

    return yaml_path


# ============================================================
# 9. WEIGHTED BCE LOSS
# ============================================================

class WeightedBCEWithLogitsLoss(nn.Module):

    def __init__(self, class_weights):
        super().__init__()

        self.register_buffer(
            "class_weights",
            class_weights.clone().detach()
        )

        self.bce = nn.BCEWithLogitsLoss(
            reduction="none"
        )

    def forward(self, prediction, target):

        loss = self.bce(prediction, target)

        # prediction shape:
        # [batch, anchors, classes]
        #
        # class_weights shape:
        # [classes]

        loss = loss * self.class_weights

        return loss


# Save original initializer
ORIGINAL_V8_INIT = v8DetectionLoss.__init__


def weighted_v8_init(self, model, *args, **kwargs):

    # Run original YOLO loss initialization
    ORIGINAL_V8_INIT(
        self,
        model,
        *args,
        **kwargs
    )

    # Replace classification BCE
    self.bce = WeightedBCEWithLogitsLoss(
        CLASS_WEIGHTS.to(self.device)
    )


# ============================================================
# 10. TRAIN ONE CONDITION
# ============================================================

def train_condition(
    condition_name,
    use_oversampling=False,
    use_loss_weighting=False
):

    print("\n")
    print("=" * 70)
    print(f"STARTING CONDITION: {condition_name}")
    print("=" * 70)

    condition_dir = WORK / condition_name
    condition_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Select training data
    # --------------------------------------------------------

    if use_oversampling:
        train_dir = OVERSAMPLED_IMAGES
    else:
        train_dir = TRAIN_IMAGES

    yaml_path = condition_dir / "dataset.yaml"

    create_yaml(
        train_dir,
        yaml_path
    )

    print(f"Training directory: {train_dir}")
    print(f"Validation directory: {VAL_IMAGES}")
    print(f"Dataset YAML: {yaml_path}")

    # --------------------------------------------------------
    # Apply loss weighting only for required conditions
    # --------------------------------------------------------

    if use_loss_weighting:

        print("Loss weighting: ENABLED")

        v8DetectionLoss.__init__ = weighted_v8_init

    else:

        print("Loss weighting: DISABLED")

        v8DetectionLoss.__init__ = ORIGINAL_V8_INIT

    try:

        # IMPORTANT:
        # Every condition starts from the same clean
        # COCO-pretrained YOLOv8n.
        model = YOLO(str(BASE_MODEL))

        print("\nTraining...")

        results = model.train(

            data=str(yaml_path),

            epochs=EPOCHS,

            imgsz=IMAGE_SIZE,

            batch=BATCH_SIZE,

            workers=WORKERS,

            device=DEVICE,

            pretrained=False,

            patience=10,

            project=str(condition_dir),

            name="training",

            exist_ok=True,

            seed=SEED,

            deterministic=True,

            plots=True,

            verbose=True,

            # Standard YOLO settings
            optimizer="AdamW",

            lr0=0.001,

            lrf=0.01,

            weight_decay=0.0005,

            warmup_epochs=3,

            cos_lr=True,

            close_mosaic=10,
        )

        print("\nTraining finished.")

        # ----------------------------------------------------
        # Copy final/best model to predictable location
        # ----------------------------------------------------

        source_best = (
            condition_dir /
            "training" /
            "weights" /
            "best.pt"
        )

        destination_best = (
            condition_dir /
            "best.pt"
        )

        if source_best.exists():

            shutil.copy2(
                source_best,
                destination_best
            )

            print(
                f"Best model saved to:\n"
                f"{destination_best}"
            )

        else:

            print(
                "WARNING: best.pt was not found at expected path."
            )

    finally:

        # ALWAYS restore original YOLO loss
        v8DetectionLoss.__init__ = ORIGINAL_V8_INIT

    # --------------------------------------------------------
    # Save experiment metadata
    # --------------------------------------------------------

    metadata = {

        "condition": condition_name,

        "base_model": str(BASE_MODEL),

        "epochs": EPOCHS,

        "imgsz": IMAGE_SIZE,

        "batch": BATCH_SIZE,

        "workers": WORKERS,

        "device": str(DEVICE),

        "seed": SEED,

        "oversampling": use_oversampling,

        "loss_weighting": use_loss_weighting,

        "rare_classes": {
            "2": "bus",
            "4": "motorcycle",
            "5": "bicycle"
        },

        "raw_class_weights": RAW_CLASS_WEIGHTS.tolist(),

        "normalized_class_weights": CLASS_WEIGHTS.tolist(),

    }

    metadata_path = (
        condition_dir /
        "experiment_metadata.json"
    )

    with open(metadata_path, "w") as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    print(
        f"Metadata saved to:\n"
        f"{metadata_path}"
    )


# ============================================================
# 11. RUN ALL FOUR ABLATIONS
# ============================================================

CONDITIONS = [

    (
        "no_balancing",
        False,
        False
    ),

    (
        "oversampling_only",
        True,
        False
    ),

    (
        "loss_weighting_only",
        False,
        True
    ),

    (
        "both",
        True,
        True
    ),

]


for condition_name, oversampling, weighting in CONDITIONS:

    train_condition(
        condition_name=condition_name,
        use_oversampling=oversampling,
        use_loss_weighting=weighting
    )


# ============================================================
# 12. FINISHED
# ============================================================

print("\n")
print("=" * 70)
print("ALL FOUR CLASS-BALANCING EXPERIMENTS COMPLETED")
print("=" * 70)

for condition_name, _, _ in CONDITIONS:

    print(
        f"{condition_name}: "
        f"{WORK / condition_name / 'best.pt'}"
    )

print("\nIMPORTANT:")
print("Evaluate all four best.pt files on the SAME untouched")
print("BDD100K TEST SET after training.")
print("Report:")
print("  - mAP@50")
print("  - mAP@50-95")
print("  - Precision")
print("  - Recall")
print("  - AP50 for bus")
print("  - AP50 for motorcycle")
print("  - AP50 for bicycle")
print("  - Recall for bus")
print("  - Recall for motorcycle")
print("  - Recall for bicycle")