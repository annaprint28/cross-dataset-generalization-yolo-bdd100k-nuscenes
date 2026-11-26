import os
import json
import shutil
from nuscenes.utils.splits import create_splits_scenes

BASE = r"PATH_TO_DATA"

PROCESSED_FOLDER = os.path.join(BASE, "processed_nuscenes")
OUTPUT_FOLDER = os.path.join(BASE, "processed_nuscenes_val")
META_FOLDER = os.path.join(BASE, "nuscenes_metadata", "v1.0-trainval")

CAMERAS = [
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT"
]

print("Loading metadata...")

with open(os.path.join(META_FOLDER, "sample_data.json"), "r") as f:
    sample_data = json.load(f)

with open(os.path.join(META_FOLDER, "sample.json"), "r") as f:
    samples = json.load(f)

with open(os.path.join(META_FOLDER, "scene.json"), "r") as f:
    scenes = json.load(f)

print(f"sample_data: {len(sample_data):,}")
print(f"samples: {len(samples):,}")
print(f"scenes: {len(scenes):,}")

# ------------------------------------------------------------
# Fast sample lookup
# ------------------------------------------------------------

sample_lookup = {
    sample["token"]: sample
    for sample in samples
}

# ------------------------------------------------------------
# Official validation scenes
# ------------------------------------------------------------

val_scenes = set(create_splits_scenes()["val"])

print(f"\nOfficial validation scenes: {len(val_scenes)}")

# ------------------------------------------------------------
# Map sample token -> scene
# ------------------------------------------------------------

print("Mapping samples to scenes...")

sample_to_scene = {}

for scene in scenes:

    scene_name = scene["name"]
    token = scene["first_sample_token"]

    while token:

        sample_to_scene[token] = scene_name

        token = sample_lookup[token]["next"]

print(f"Mapped samples: {len(sample_to_scene):,}")

# ------------------------------------------------------------
# Build filename -> sample token lookup
# ------------------------------------------------------------

print("Building image lookup...")

filename_to_sample = {}

for sd in sample_data:

    filename = os.path.basename(sd["filename"])

    filename_to_sample[filename] = sd["sample_token"]

print(f"Metadata filenames indexed: {len(filename_to_sample):,}")

# ------------------------------------------------------------
# Find validation images
# ------------------------------------------------------------

print("\nFinding validation images...")

val_images = {}

for camera in CAMERAS:

    source_folder = os.path.join(PROCESSED_FOLDER, camera)

    if not os.path.isdir(source_folder):
        print(f"ERROR: Missing folder: {source_folder}")
        continue

    val_images[camera] = []

    for filename in os.listdir(source_folder):

        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        sample_token = filename_to_sample.get(filename)

        if sample_token is None:
            print(f"WARNING: Metadata match not found: {filename}")
            continue

        scene_name = sample_to_scene.get(sample_token)

        if scene_name in val_scenes:
            val_images[camera].append(filename)

# ------------------------------------------------------------
# Copy validation images
# ------------------------------------------------------------

print("\nCopying validation images...")

total = 0

for camera in CAMERAS:

    filenames = val_images.get(camera, [])

    output_folder = os.path.join(OUTPUT_FOLDER, camera)

    os.makedirs(output_folder, exist_ok=True)

    for filename in filenames:

        source = os.path.join(
            PROCESSED_FOLDER,
            camera,
            filename
        )

        destination = os.path.join(
            output_folder,
            filename
        )

        shutil.copy2(source, destination)

    print(f"{camera}: {len(filenames)} images")

    total += len(filenames)

# ------------------------------------------------------------
# Count unique validation samples
# ------------------------------------------------------------

unique_samples = set()

for camera in CAMERAS:

    for filename in val_images.get(camera, []):

        unique_samples.add(
            filename_to_sample[filename]
        )

# ------------------------------------------------------------
# Final verification
# ------------------------------------------------------------

print("\n========================================")
print("VALIDATION DATASET CREATED")
print("========================================")

print(f"Total images: {total}")
print(f"Unique samples: {len(unique_samples)}")
print(f"Expected images: 972")
print(f"Expected samples: 162")
print(f"Output folder: {OUTPUT_FOLDER}")

if total == 972 and len(unique_samples) == 162:

    print("\nSUCCESS: 972 validation images created correctly.")

else:

    print("\nWARNING: Expected 972 images and 162 samples.")