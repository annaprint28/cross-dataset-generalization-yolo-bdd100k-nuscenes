import os
import cv2
import numpy as np

# ══════════════════════════════════════════
# SETTINGS
# ══════════════════════════════════════════
BASE = r"PATH_TO_DATA"

SPLITS = {
    "val"  : os.path.join(BASE, "bdd100k", "images", "100k", "val"),
    "test" : os.path.join(BASE, "bdd100k", "images", "100k", "test"),
}

OUTPUT_BASE = os.path.join(BASE, "processed_images")
IMG_SIZE    = (640, 640)

# ══════════════════════════════════════════
# PREPROCESS SINGLE IMAGE
# ══════════════════════════════════════════
def preprocess_image(image_path, save_path):
    """
    - Load image
    - Resize to 640x640
    - Convert BGR to RGB
    - Normalize 0-255 to 0-1
    - Save
    """
    img = cv2.imread(image_path)

    if img is None:
        print(f"Skipping: {image_path}")
        return False

    # Resize
    img = cv2.resize(img, IMG_SIZE)

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize
    img = img / 255.0

    # Convert back for saving
    img = (img * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Save
    cv2.imwrite(save_path, img)
    return True

# ══════════════════════════════════════════
# PREPROCESS ALL IMAGES IN A SPLIT
# ══════════════════════════════════════════
def process_split(split_name, input_folder):
    """
    Process all images in val or test folder
    """

    # Check if input folder exists
    if not os.path.exists(input_folder):
        print(f"SKIPPING {split_name} — folder not found:")
        print(f"  {input_folder}")
        return

    # Create output folder
    output_folder = os.path.join(OUTPUT_BASE, split_name)
    os.makedirs(output_folder, exist_ok=True)

    # Get all image files
    all_images = [
        f for f in os.listdir(input_folder)
        if f.endswith(('.jpg', '.jpeg', '.png'))
    ]

    print(f"\n{'='*40}")
    print(f"Processing {split_name.upper()} images")
    print(f"Total images : {len(all_images)}")
    print(f"Input        : {input_folder}")
    print(f"Output       : {output_folder}")
    print(f"{'='*40}")

    success = 0
    failed  = 0

    for i, filename in enumerate(all_images):
        input_path  = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)

        result = preprocess_image(input_path, output_path)

        if result:
            success += 1
        else:
            failed += 1

        # Show progress every 500 images
        if (i + 1) % 500 == 0:
            print(f"Progress: {i+1}/{len(all_images)} done ✓")

    print(f"\nResults for {split_name.upper()}:")
    print(f"  Successfully processed : {success}")
    print(f"  Failed                 : {failed}")
    print(f"  Saved to               : {output_folder}")

# ══════════════════════════════════════════
# VERIFY OUTPUT
# ══════════════════════════════════════════
def verify_output():
    print(f"\n{'='*40}")
    print("VERIFICATION")
    print(f"{'='*40}")

    for split_name in SPLITS.keys():
        output_folder = os.path.join(OUTPUT_BASE, split_name)

        if os.path.exists(output_folder):
            count = len(os.listdir(output_folder))
            print(f"{split_name.upper():10s} : {count} images")
        else:
            print(f"{split_name.upper():10s} : folder not found")

# ══════════════════════════════════════════
# RUN
# ══════════════════════════════════════════
if __name__ == "__main__":
    print("="*40)
    print("  VAL & TEST PREPROCESSING STARTED")
    print("="*40)

    # Process val and test
    for split_name, input_folder in SPLITS.items():
        process_split(split_name, input_folder)

    # Verify all outputs
    verify_output()

    print(f"\n{'='*40}")
    print("ALL DONE!")
    print("="*40)