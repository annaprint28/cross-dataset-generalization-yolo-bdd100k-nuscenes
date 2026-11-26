import os
import json
import math
import numpy as np
import cv2
from pathlib import Path
from pyquaternion import Quaternion

# ============================================================
# PATHS
# ============================================================

BASE = Path(r"PATH_TO_DATA")

META = BASE / "nuscenes_metadata" / "v1.0-trainval"
IMAGE_ROOT = BASE / "processed_nuscenes_val"
LABEL_ROOT = IMAGE_ROOT / "labels"

# Original nuScenes camera resolution
ORIG_W = 1600
ORIG_H = 900

# Processed image resolution
PROC_W = 640
PROC_H = 640

# ============================================================
# SIX COMMON CLASSES
# ============================================================

CLASS_MAP = {
    "human.pedestrian": 0,
    "vehicle.car": 1,
    "vehicle.bus.bendy": 2,
    "vehicle.bus.rigid": 2,
    "vehicle.truck": 3,
    "vehicle.motorcycle": 4,
    "vehicle.bicycle": 5,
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
# LOAD JSON
# ============================================================

def load_json(filename):
    path = META / filename
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


print("Loading nuScenes metadata...")

sample_data = load_json("sample_data.json")
samples = load_json("sample.json")
annotations = load_json("sample_annotation.json")
instances = load_json("instance.json")
categories = load_json("category.json")
calibrated_sensors = load_json("calibrated_sensor.json")
ego_poses = load_json("ego_pose.json")

print(f"sample_data: {len(sample_data):,}")
print(f"samples: {len(samples):,}")
print(f"annotations: {len(annotations):,}")
print(f"instances: {len(instances):,}")
print(f"categories: {len(categories):,}")
print(f"calibrated_sensors: {len(calibrated_sensors):,}")
print(f"ego_poses: {len(ego_poses):,}")

# ============================================================
# CREATE LOOKUP DICTIONARIES
# ============================================================

print("\nCreating lookup tables...")

sample_data_by_filename = {
    os.path.basename(x["filename"]): x
    for x in sample_data
}

sample_data_by_token = {
    x["token"]: x
    for x in sample_data
}

samples_by_token = {
    x["token"]: x
    for x in samples
}

annotations_by_sample = {}

for ann in annotations:
    annotations_by_sample.setdefault(
        ann["sample_token"], []
    ).append(ann)

instances_by_token = {
    x["token"]: x
    for x in instances
}

categories_by_token = {
    x["token"]: x
    for x in categories
}

calibrated_by_token = {
    x["token"]: x
    for x in calibrated_sensors
}

ego_by_token = {
    x["token"]: x
    for x in ego_poses
}

# ============================================================
# CATEGORY RESOLUTION
# ============================================================

def get_class_id(annotation):
    """
    Resolve:

    annotation
        -> instance_token
        -> instance.json
        -> category_token
        -> category.json
        -> category name
    """

    instance_token = annotation["instance_token"]

    instance = instances_by_token.get(instance_token)

    if instance is None:
        return None

    category_token = instance["category_token"]

    category = categories_by_token.get(category_token)

    if category is None:
        return None

    category_name = category["name"]

    # Exact vehicle categories
    if category_name in CLASS_MAP:
        return CLASS_MAP[category_name]

    # All human pedestrian subclasses -> person
    if category_name.startswith("human.pedestrian"):
        return 0

    return None


# ============================================================
# QUATERNION / TRANSFORMATION FUNCTIONS
# ============================================================

def transform_point_global_to_camera(
    point_global,
    ego_pose,
    calibrated_sensor
):
    """
    Transform a 3D point:

    GLOBAL
       ↓
    EGO VEHICLE
       ↓
    CAMERA
    """

    point = np.asarray(point_global, dtype=np.float64)

    # -------------------------
    # Global -> Ego
    # -------------------------

    ego_translation = np.asarray(
        ego_pose["translation"],
        dtype=np.float64
    )

    ego_rotation = Quaternion(
        ego_pose["rotation"]
    )

    point = point - ego_translation
    point = ego_rotation.inverse.rotate(point)

    # -------------------------
    # Ego -> Camera
    # -------------------------

    cam_translation = np.asarray(
        calibrated_sensor["translation"],
        dtype=np.float64
    )

    cam_rotation = Quaternion(
        calibrated_sensor["rotation"]
    )

    point = point - cam_translation
    point = cam_rotation.inverse.rotate(point)

    return point


def get_box_corners(annotation):
    """
    Generate the 8 corners of a nuScenes 3D bounding box.

    nuScenes size format:
        [width, length, height]

    Returns:
        8 x 3 numpy array
    """

    width, length, height = annotation["size"]

    # Local box corners
    x = length / 2.0
    y = width / 2.0
    z = height / 2.0

    corners = np.array([
        [ x,  y,  z],
        [ x, -y,  z],
        [-x, -y,  z],
        [-x,  y,  z],
        [ x,  y, -z],
        [ x, -y, -z],
        [-x, -y, -z],
        [-x,  y, -z],
    ], dtype=np.float64)

    # Rotate according to box orientation
    box_rotation = Quaternion(
        annotation["rotation"]
    )

    corners = np.array([
        box_rotation.rotate(corner)
        for corner in corners
    ])

    # Translate to global position
    center = np.asarray(
        annotation["translation"],
        dtype=np.float64
    )

    corners += center

    return corners


# ============================================================
# PROJECT 3D BOX TO 2D IMAGE
# ============================================================

def project_box(annotation, ego_pose, calibrated_sensor):
    """
    Project a 3D nuScenes bounding box into the camera image.

    Returns:
        x_min, y_min, x_max, y_max
    """

    # Camera intrinsic matrix
    intrinsic = np.asarray(
        calibrated_sensor["camera_intrinsic"],
        dtype=np.float64
    )

    # Generate 3D corners
    corners_global = get_box_corners(annotation)

    corners_camera = []

    for corner in corners_global:

        point_camera = transform_point_global_to_camera(
            corner,
            ego_pose,
            calibrated_sensor
        )

        # Keep points in front of camera
        if point_camera[2] > 0.1:
            corners_camera.append(point_camera)

    # If no corner is visible
    if len(corners_camera) == 0:
        return None

    corners_camera = np.asarray(
        corners_camera,
        dtype=np.float64
    )

    # Project camera coordinates -> original 1600x900 image
    projected = []

    for point in corners_camera:

        x, y, z = point

        u = (
            intrinsic[0, 0] * x / z
            + intrinsic[0, 2]
        )

        v = (
            intrinsic[1, 1] * y / z
            + intrinsic[1, 2]
        )

        projected.append([u, v])

    projected = np.asarray(projected)

    x_min = projected[:, 0].min()
    y_min = projected[:, 1].min()
    x_max = projected[:, 0].max()
    y_max = projected[:, 1].max()

    # ========================================================
    # SCALE FROM ORIGINAL 1600x900
    # TO PROCESSED 640x640
    # ========================================================

    x_min *= PROC_W / ORIG_W
    x_max *= PROC_W / ORIG_W

    y_min *= PROC_H / ORIG_H
    y_max *= PROC_H / ORIG_H

    # Clip to processed image
    x_min = max(0.0, min(PROC_W, x_min))
    y_min = max(0.0, min(PROC_H, y_min))
    x_max = max(0.0, min(PROC_W, x_max))
    y_max = max(0.0, min(PROC_H, y_max))

    # Reject invalid / extremely small boxes
    width = x_max - x_min
    height = y_max - y_min

    if width <= 2 or height <= 2:
        return None

    return x_min, y_min, x_max, y_max


# ============================================================
# CONVERT TO YOLO FORMAT
# ============================================================

def bbox_to_yolo(class_id, bbox):
    """
    Convert:

        x_min, y_min, x_max, y_max

    to:

        class x_center y_center width height
    """

    x_min, y_min, x_max, y_max = bbox

    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0

    width = x_max - x_min
    height = y_max - y_min

    x_center /= PROC_W
    y_center /= PROC_H
    width /= PROC_W
    height /= PROC_H

    # Keep values safely within [0, 1]
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    width = max(0.0, min(1.0, width))
    height = max(0.0, min(1.0, height))

    return (
        f"{class_id} "
        f"{x_center:.6f} "
        f"{y_center:.6f} "
        f"{width:.6f} "
        f"{height:.6f}"
    )


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_image(image_path):

    filename = image_path.name

    # Find nuScenes sample_data record
    sd = sample_data_by_filename.get(filename)

    if sd is None:
        return []

    sample_token = sd["sample_token"]

    # Camera calibration
    calibrated_sensor = calibrated_by_token.get(
        sd["calibrated_sensor_token"]
    )

    if calibrated_sensor is None:
        return []

    # Ego pose
    ego_pose = ego_by_token.get(
        sd["ego_pose_token"]
    )

    if ego_pose is None:
        return []

    # Annotations belonging to this sample
    sample_annotations = annotations_by_sample.get(
        sample_token,
        []
    )

    labels = []

    for annotation in sample_annotations:

        # Resolve category
        class_id = get_class_id(annotation)

        if class_id is None:
            continue

        # Project 3D box -> 2D box
        bbox = project_box(
            annotation,
            ego_pose,
            calibrated_sensor
        )

        if bbox is None:
            continue

        # YOLO line
        label = bbox_to_yolo(
            class_id,
            bbox
        )

        labels.append(label)

    return labels


# ============================================================
# MAIN
# ============================================================

print("\nGenerating YOLO ground-truth labels...")

LABEL_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

# Find all processed images
image_files = list(
    IMAGE_ROOT.rglob("*.jpg")
)

# Do not process anything inside labels folder
image_files = [
    p for p in image_files
    if "labels" not in p.parts
]

print(f"Images found: {len(image_files)}")

total_labels = 0
images_with_labels = 0
images_without_labels = 0

class_counts = {
    name: 0
    for name in CLASS_NAMES
}

for i, image_path in enumerate(image_files, start=1):

    labels = process_image(image_path)

    # Preserve camera folder structure
    relative_path = image_path.relative_to(
        IMAGE_ROOT
    )

    label_path = (
        LABEL_ROOT
        / relative_path.parent
        / (relative_path.stem + ".txt")
    )

    label_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        label_path,
        "w",
        encoding="utf-8"
    ) as f:

        if labels:
            f.write("\n".join(labels))
            f.write("\n")

    if labels:
        images_with_labels += 1
        total_labels += len(labels)

        for line in labels:
            class_id = int(line.split()[0])
            class_counts[
                CLASS_NAMES[class_id]
            ] += 1

    else:
        images_without_labels += 1

    # Progress
    if i % 100 == 0 or i == len(image_files):
        print(
            f"Processed {i}/{len(image_files)} "
            f"| labels: {total_labels}"
        )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 50)
print("NUScenes YOLO LABEL GENERATION COMPLETE")
print("=" * 50)

print(f"Images processed       : {len(image_files)}")
print(f"Images with labels     : {images_with_labels}")
print(f"Images without labels  : {images_without_labels}")
print(f"Total bounding boxes   : {total_labels}")

print("\nClass distribution:")

for class_name in CLASS_NAMES:
    print(
        f"{class_name:12s}: "
        f"{class_counts[class_name]}"
    )

print("\nLabel directory:")
print(LABEL_ROOT)

print("\nExpected classes:")
for i, name in enumerate(CLASS_NAMES):
    print(f"{i}: {name}")

print("\nDONE.")