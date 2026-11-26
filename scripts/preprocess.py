import cv2
import os
import numpy as np
import pandas as pd

# ══════════════════════════════════════════
# SETTINGS — change paths if needed
# ══════════════════════════════════════════
BDD100K_IMAGES = BDD100K_IMAGES = r"PATH_TO_DATA\bdd100k\images\100k\train"
OUTPUT_FOLDER  = OUTPUT_FOLDER  = r"PATH_TO_DATA\processed_imagesclear"
IMG_SIZE       = (640, 640)

# ══════════════════════════════════════════
# STEP 1 — Process Single Image
# ══════════════════════════════════════════
def preprocess_image(image_path, save_path):
    # Load image
    img = cv2.imread(image_path)

    if img is None:
        print(f"Skipping (could not load): {image_path}")
        return False

    # Resize to 640x640
    img = cv2.resize(img, IMG_SIZE)

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize 0-255 to 0-1
    img = img / 255.0

    # Convert back for saving
    img = (img * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Save
    cv2.imwrite(save_path, img)
    return True

# ══════════════════════════════════════════
# STEP 2 — Process All Images
# ══════════════════════════════════════════
def process_all_images():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # Get all image files
    all_images = [
        f for f in os.listdir(BDD100K_IMAGES)
        if f.endswith(('.jpg', '.jpeg', '.png'))
    ]

    print(f"Total images found: {len(all_images)}")
    print("Starting preprocessing...\n")

    success = 0
    failed  = 0

    for i, filename in enumerate(all_images):
        input_path  = os.path.join(BDD100K_IMAGES, filename)
        output_path = os.path.join(OUTPUT_FOLDER,  filename)

        result = preprocess_image(input_path, output_path)

        if result:
            success += 1
        else:
            failed += 1

        # Show progress every 500 images
        if (i + 1) % 500 == 0:
            print(f"Progress: {i+1}/{len(all_images)} done ✓")

    print(f"\n{'='*40}")
    print(f"Preprocessing Complete!")
    print(f"Successfully processed : {success}")
    print(f"Failed                 : {failed}")
    print(f"Saved to               : {OUTPUT_FOLDER}")
    print(f"{'='*40}")

# ══════════════════════════════════════════
# STEP 3 — Verify Output
# ══════════════════════════════════════════
def verify_output():
    processed = os.listdir(OUTPUT_FOLDER)
    print(f"\nVerification:")
    print(f"Images in output folder: {len(processed)}")

    # Show first 5 filenames
    print("Sample files:")
    for f in processed[:5]:
        print(f"  → {f}")

# ══════════════════════════════════════════
# RUN
# ══════════════════════════════════════════
if __name__ == "__main__":
    print("="*40)
    print("  IMAGE PREPROCESSING STARTED")
    print("="*40 + "\n")

    process_all_images()
    verify_output()