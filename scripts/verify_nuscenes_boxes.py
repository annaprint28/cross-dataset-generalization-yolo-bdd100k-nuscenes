import cv2
import random
from pathlib import Path

BASE = Path(r"PATH_TO_DATA")
IMAGE_ROOT = BASE / "processed_nuscenes_val"
LABEL_ROOT = IMAGE_ROOT / "labels"
OUTPUT_ROOT = BASE / "nuscenes_box_verification"

CLASS_NAMES = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
]

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Collect images that actually have labels
items = []

for image_path in IMAGE_ROOT.rglob("*.jpg"):

    if "labels" in image_path.parts:
        continue

    label_path = (
        LABEL_ROOT
        / image_path.relative_to(IMAGE_ROOT).parent
        / (image_path.stem + ".txt")
    )

    if label_path.exists() and label_path.stat().st_size > 0:
        items.append((image_path, label_path))

print(f"Images with labels available: {len(items)}")

# Fixed seed so verification is reproducible
random.seed(42)

selected = random.sample(
    items,
    min(30, len(items))
)

print(f"Selecting {len(selected)} images...")

for index, (image_path, label_path) in enumerate(selected, start=1):

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    h, w = image.shape[:2]

    with open(label_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for line in lines:

        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])

        x_center = float(parts[1]) * w
        y_center = float(parts[2]) * h
        box_w = float(parts[3]) * w
        box_h = float(parts[4]) * h

        x1 = int(x_center - box_w / 2)
        y1 = int(y_center - box_h / 2)
        x2 = int(x_center + box_w / 2)
        y2 = int(y_center + box_h / 2)

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )

        label = CLASS_NAMES[class_id]

        cv2.putText(
            image,
            label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

    output_path = (
        OUTPUT_ROOT / f"{index:02d}_{image_path.name}"
    )

    cv2.imwrite(
        str(output_path),
        image
    )

    print(f"{index:02d}: {image_path.name}")

print("\nVerification images created:")
print(OUTPUT_ROOT)