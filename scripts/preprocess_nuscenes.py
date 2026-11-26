import os
import cv2
import numpy as np

# ══════════════════════════════════════════
# SETTINGS
# ══════════════════════════════════════════
BASE            = r"PATH_TO_DATA"
NUSCENES_PATH   = os.path.join(BASE, "nuScenes")
SAMPLES_FOLDER  = os.path.join(NUSCENES_PATH, "samples")
OUTPUT_FOLDER   = os.path.join(BASE, "processed_nuscenes")
IMG_SIZE        = (640, 640)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ══════════════════════════════════════════
# PREPROCESS SINGLE IMAGE
# ══════════════════════════════════════════
def preprocess_image(image_path, save_path):
    frame = cv2.imdecode(
        np.fromfile(image_path, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )
    if frame is None:
        return False

    # Resize to 640x640
    frame = cv2.resize(frame, IMG_SIZE)

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Normalize
    frame = frame / 255.0
    frame = (frame * 255).astype(np.uint8)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Save
    cv2.imencode('.jpg', frame)[1].tofile(save_path)
    return True


# ══════════════════════════════════════════
# PROCESS ALL CAMERAS
# ══════════════════════════════════════════
def process_nuscenes():
    print("="*50)
    print("  NUSCENES PREPROCESSING")
    print("="*50)

    # nuScenes has multiple cameras
    cameras = [
        "CAM_FRONT",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
    ]

    total_success = 0
    total_failed  = 0

    for camera in cameras:
        cam_folder = os.path.join(SAMPLES_FOLDER, camera)

        if not os.path.exists(cam_folder):
            print(f"Skipping {camera} — folder not found")
            continue

        # Create output folder for this camera
        out_folder = os.path.join(OUTPUT_FOLDER, camera)
        os.makedirs(out_folder, exist_ok=True)

        # Get all images
        images = [
            f for f in os.listdir(cam_folder)
            if f.endswith(('.jpg', '.jpeg', '.png'))
        ]

        print(f"\n{'='*40}")
        print(f"Camera : {camera}")
        print(f"Images : {len(images)}")
        print(f"{'='*40}")

        success = 0
        failed  = 0

        for i, filename in enumerate(images):
            input_path  = os.path.join(cam_folder, filename)
            output_path = os.path.join(out_folder,  filename)

            result = preprocess_image(input_path, output_path)

            if result:
                success += 1
            else:
                failed  += 1

            if (i + 1) % 50 == 0:
                print(f"Progress: {i+1}/{len(images)} done ✓")

        print(f"Done! Success: {success} Failed: {failed}")
        total_success += success
        total_failed  += failed

    print(f"\n{'='*50}")
    print(f"NUSCENES PREPROCESSING COMPLETE!")
    print(f"{'='*50}")
    print(f"Total processed : {total_success}")
    print(f"Total failed    : {total_failed}")
    print(f"Saved to        : {OUTPUT_FOLDER}")


# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════
if __name__ == "__main__":
    process_nuscenes()