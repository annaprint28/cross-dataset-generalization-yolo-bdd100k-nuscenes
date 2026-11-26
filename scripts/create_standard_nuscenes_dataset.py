from pathlib import Path
import shutil

BASE = Path(r"PATH_TO_DATA")

SOURCE = BASE / "processed_nuscenes_val"
DEST = BASE / "processed_nuscenes_yolo"

CAMERAS = [
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
]

print("=" * 70)
print("CREATING STANDARD YOLO DATASET")
print("=" * 70)

total_images = 0
total_labels = 0

for camera in CAMERAS:

    source_images = SOURCE / camera
    source_labels = SOURCE / "labels" / camera

    dest_images = DEST / "images" / "val" / camera
    dest_labels = DEST / "labels" / "val" / camera

    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)

    images = list(source_images.glob("*.jpg"))

    copied_images = 0
    copied_labels = 0

    for image in images:

        # Copy image
        shutil.copy2(
            image,
            dest_images / image.name
        )

        copied_images += 1
        total_images += 1

        # Matching label
        source_label = source_labels / (image.stem + ".txt")
        dest_label = dest_labels / (image.stem + ".txt")

        # Every image gets a label file.
        # Empty files represent images with no visible target objects.
        if source_label.exists():
            shutil.copy2(source_label, dest_label)
        else:
            dest_label.touch()

        copied_labels += 1
        total_labels += 1

    print(
        f"{camera:16s}: "
        f"{copied_images} images, "
        f"{copied_labels} labels"
    )

# Create YAML
yaml_path = BASE / "nuscenes_standard.yaml"

yaml_text = """path: PATH_TO_DATA/processed_nuscenes_yolo

train:
  - images/val/CAM_BACK
  - images/val/CAM_BACK_LEFT
  - images/val/CAM_BACK_RIGHT
  - images/val/CAM_FRONT
  - images/val/CAM_FRONT_LEFT
  - images/val/CAM_FRONT_RIGHT

val:
  - images/val/CAM_BACK
  - images/val/CAM_BACK_LEFT
  - images/val/CAM_BACK_RIGHT
  - images/val/CAM_FRONT
  - images/val/CAM_FRONT_LEFT
  - images/val/CAM_FRONT_RIGHT

names:
  0: person
  1: car
  2: bus
  3: truck
  4: motorcycle
  5: bicycle
"""

yaml_path.write_text(yaml_text, encoding="utf-8")

print()
print("=" * 70)
print("DATASET CREATION COMPLETE")
print("=" * 70)
print(f"Total images : {total_images}")
print(f"Total labels : {total_labels}")
print()
print(f"Dataset: {DEST}")
print(f"YAML   : {yaml_path}")
print()
print("DONE.")