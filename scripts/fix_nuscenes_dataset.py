from pathlib import Path
import shutil

BASE = Path(r"PATH_TO_DATA")
DATASET = BASE / "processed_nuscenes_val"
SOURCE_LABELS = DATASET / "labels"

CAMERAS = [
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
]

print("=" * 60)
print("FIXING NUScenes YOLO DATASET STRUCTURE")
print("=" * 60)

if not SOURCE_LABELS.exists():
    raise FileNotFoundError(
        f"Labels folder not found:\n{SOURCE_LABELS}"
    )

total_copied = 0

for camera in CAMERAS:

    image_folder = DATASET / camera
    source_folder = SOURCE_LABELS / camera

    # Ultralytics-compatible label folder
    target_folder = image_folder / "labels"

    target_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    if not source_folder.exists():
        print(f"\nWARNING: No source labels for {camera}")
        continue

    source_files = list(source_folder.glob("*.txt"))

    copied = 0

    for source_file in source_files:

        target_file = target_folder / source_file.name

        shutil.copy2(
            source_file,
            target_file
        )

        copied += 1
        total_copied += 1

    print(
        f"{camera:16s}: "
        f"{copied} labels copied"
    )

print("\n" + "=" * 60)
print("LABEL STRUCTURE FIX COMPLETE")
print("=" * 60)

print(f"Total labels copied: {total_copied}")

print("\nNew structure:")
print(
    r"PATH_TO_DATA\processed_nuscenes_val\CAM_FRONT\labels"
)

print("\nOriginal labels were NOT deleted.")
print("The original labels folder is still available.")

print("\nDONE.")