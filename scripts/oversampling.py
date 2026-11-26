import os
import shutil

# --- CONFIGURATION ---
# Replace with the absolute path to your multimodal_dataset folder if running externally
BASE_DIR = r"PATH_TO_DATA\multimodal_dataset"

LBL_DIR = os.path.join(BASE_DIR, "train", "labels")
IMG_DIR = os.path.join(BASE_DIR, "train", "images")

# Your Class IDs from your data: 2: bus, 4: motorcycle, 5: bicycle
RARE_CLASSES = {2, 4, 5}  
MULTIPLIER = 4  # Generates 4 duplicates per rare image

def oversample_rare_classes():
    if not os.path.exists(LBL_DIR) or not os.path.exists(IMG_DIR):
        print(f"Error: Could not find directories.\nLabels: {LBL_DIR}\nImages: {IMG_DIR}")
        return

    print("Scanning dataset for rare classes...")
    copied_count = 0

    # Iterate through the labels folder
    for file in os.listdir(LBL_DIR):
        if not file.endswith('.txt'): 
            continue
        
        lbl_path = os.path.join(LBL_DIR, file)
        
        # Read the file to look for target class IDs
        with open(lbl_path, 'r') as f:
            lines = f.readlines()
            
        contains_rare = any(int(line.split()[0]) in RARE_CLASSES for line in lines if line.strip())
        
        if contains_rare:
            base_name = os.path.splitext(file)[0]
            
            # Find matching image file (checks for both .jpg and .png variants)
            img_ext = None
            for ext in ['.jpg', '.png', '.jpeg']:
                if os.path.exists(os.path.join(IMG_DIR, base_name + ext)):
                    img_ext = ext
                    break
            
            if img_ext:
                img_path = os.path.join(IMG_DIR, base_name + img_ext)
                
                # Create the duplicate files
                for i in range(MULTIPLIER):
                    new_name = f"{base_name}_raredup_{i}"
                    
                    new_img_path = os.path.join(IMG_DIR, new_name + img_ext)
                    new_lbl_path = os.path.join(LBL_DIR, new_name + ".txt")
                    
                    shutil.copy(img_path, new_img_path)
                    shutil.copy(lbl_path, new_lbl_path)
                    copied_count += 1
            else:
                print(f"Warning: Missing corresponding image file for label: {file}")

    print(f"Success! Created {copied_count} new balanced training samples.")

if __name__ == "__main__":
    oversample_rare_classes()