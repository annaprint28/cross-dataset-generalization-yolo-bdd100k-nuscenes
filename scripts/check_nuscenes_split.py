import json
import os
from nuscenes.utils.splits import create_splits_scenes

BASE = r"PATH_TO_DATA\nuscenes_metadata\v1.0-trainval"
IMAGE_FOLDER = r"PATH_TO_DATA\processed_nuscenes\CAM_FRONT"

with open(os.path.join(BASE, "scene.json"), encoding="utf-8") as f:
    scenes = json.load(f)

with open(os.path.join(BASE, "sample.json"), encoding="utf-8") as f:
    samples = json.load(f)

with open(os.path.join(BASE, "sample_data.json"), encoding="utf-8") as f:
    sample_data = json.load(f)

val_scenes = set(create_splits_scenes()["val"])

sample_by_token = {x["token"]: x for x in samples}

sample_to_scene = {}

for scene in scenes:
    token = scene["first_sample_token"]

    while token:
        sample_to_scene[token] = scene["name"]
        token = sample_by_token[token]["next"]

image_names = set(os.listdir(IMAGE_FOLDER))

matches = [
    x for x in sample_data
    if x.get("filename", "").split("/")[-1] in image_names
]

validation_matches = [
    x for x in matches
    if sample_to_scene[x["sample_token"]] in val_scenes
]

validation_samples = set(
    x["sample_token"] for x in validation_matches
)

print("Total processed CAM_FRONT images:", len(image_names))
print("Matched metadata images:", len(matches))
print("Validation CAM_FRONT images:", len(validation_matches))
print("Validation samples:", len(validation_samples))
print("Expected images across 6 cameras:", len(validation_samples) * 6)

print()
print("Validation scenes represented:")

for scene in sorted(
    set(sample_to_scene[x["sample_token"]] for x in validation_matches)
):
    count = sum(
        1 for x in validation_matches
        if sample_to_scene[x["sample_token"]] == scene
    )
    print(scene, "->", count, "samples")