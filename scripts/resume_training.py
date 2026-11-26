from multiprocessing import freeze_support
import os

def main():
    from ultralytics import YOLO

    # 1. BASE DIRECTORIES
    BASE = r"PATH_TO_DATA\balanced_training_codes"
    YAML_FILE = os.path.join(BASE, "balanced_training_codes", "bdd100k.yaml")

    RESUME_MODELS = {
        "YOLOv8n": r"runs\YOLOv8n_100ep\weights\last.pt",
    }

    print("="*50)
    print("   RESUMING YOLO TRAINING (EXTENDED)")
    print("="*50)

    # Check which models have last.pt
    print("\nChecking saved weights:")
    for name, rel_path in RESUME_MODELS.items():
        full_path = os.path.join(BASE, rel_path)
        exists    = "✅ Found" if os.path.exists(full_path) else "❌ Not found"
        print(f"  {name:10s}: {exists}")

    # Resume each model loop
    for name, rel_path in RESUME_MODELS.items():
        full_path = os.path.join(BASE, rel_path)

        if not os.path.exists(full_path):
            print(f"\n{name} ⚠️ Skipping — last.pt not found")
            print(f"  Expected Path: {full_path}")
            continue

        print(f"\n{'='*50}")
        print(f"  Resuming {name}")
        print(f"  From    : {full_path}")
        print(f"  Target  : Overriding to 100 epochs total")
        print(f"{'='*50}")

        try:
            # Load the checkpoint weight file
            model = YOLO(full_path)
            
            # Execute training with parameter overrides
            model.train(
                data   = YAML_FILE, # Explicit data path is required when overriding epochs
                resume = True,
                epochs = 100,       # Safely forces training to continue to 100 epochs
            )
            print(f"\n{name} ✅ Training Complete!")

        except Exception as e:
            print(f"\n{name} ❌ Error during training loop: {e}")
            continue

    print("\n" + "="*50)
    print("ALL RUNS PROCESSED SUCCESSFULLY!")
    print("="*50)

if __name__ == '__main__':
    freeze_support()
    main()