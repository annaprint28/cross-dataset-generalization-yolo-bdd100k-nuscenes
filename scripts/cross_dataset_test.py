import os
import torch
import cv2
import numpy as np
import pandas as pd
import time
from ultralytics import YOLO

# ══════════════════════════════════════════
# SETTINGS
# ══════════════════════════════════════════
BASE            = r"PATH_TO_DATA"
NUSCENES_FOLDER = os.path.join(BASE, "processed_nuscenes")
OUTPUT_FOLDER   = os.path.join(BASE, "cross_dataset_results_small")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"

# ── Model paths ──
MODEL_PATHS = {
    "YOLOv8s" : os.path.join(BASE, "runs.vs", "YOLOv8s_100ep",  "weights", "best.pt"),
    "YOLOv9s" : os.path.join(BASE, "runs.vs", "YOLOv9s_100ep",  "weights", "best.pt"),
    "YOLOv11s": os.path.join(BASE, "runs.vs", "YOLOv11s_100ep", "weights", "best.pt"),
    "YOLOv12s": os.path.join(BASE, "runs.vs", "YOLOv12s_100ep", "weights", "best.pt"),
}

# ── Class names matching training ──
CLASS_NAMES = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign"
]

# ══════════════════════════════════════════
# LOAD NUSCENES IMAGES
# ══════════════════════════════════════════
def load_nuscenes_images():
    cameras = [
        "CAM_FRONT",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
    ]

    all_images = []

    print("Loading nuScenes images...")
    for camera in cameras:
        cam_folder = os.path.join(NUSCENES_FOLDER, camera)

        if not os.path.exists(cam_folder):
            print(f"  Skipping {camera} — not found")
            continue

        images = [
            os.path.join(cam_folder, f)
            for f in os.listdir(cam_folder)
            if f.endswith(('.jpg', '.jpeg', '.png'))
        ]
        all_images.extend(images)
        print(f"  {camera}: {len(images)} images")

    print(f"\nTotal nuScenes images: {len(all_images)}")
    return all_images


# ══════════════════════════════════════════
# TEST SINGLE MODEL ON NUSCENES
# ══════════════════════════════════════════
def test_model(name, model_path, image_paths):
    print(f"\n{'='*50}")
    print(f"  Testing {name} on nuScenes")
    print(f"{'='*50}")

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found!")
        print(f"Path: {model_path}")
        return None

    model = YOLO(model_path)
    print(f"Model loaded ✅")

    total_detections  = 0
    class_counts      = {cls: 0 for cls in CLASS_NAMES}
    confidence_scores = []
    inference_times   = []
    processed         = 0
    sample_saved      = 0

    samples_folder = os.path.join(OUTPUT_FOLDER, f"{name}_samples")
    os.makedirs(samples_folder, exist_ok=True)

    for i, img_path in enumerate(image_paths):
        frame = cv2.imdecode(
            np.fromfile(img_path, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )
        if frame is None:
            continue

        # Run detection
        start = time.time()
        preds = model(frame, verbose=False, conf=0.3)
        end   = time.time()

        inference_times.append((end - start) * 1000)

        # Count detections
        if preds[0].boxes is not None:
            for box in preds[0].boxes:
                class_id = int(box.cls[0])
                conf     = float(box.conf[0])
                total_detections += 1
                confidence_scores.append(conf)
                if class_id < len(CLASS_NAMES):
                    class_counts[CLASS_NAMES[class_id]] += 1

        # Save first 5 sample detection images
        if sample_saved < 5:
            annotated = preds[0].plot()
            save_path = os.path.join(
                samples_folder,
                f"sample_{sample_saved+1}.jpg"
            )
            cv2.imencode('.jpg', annotated)[1].tofile(save_path)
            sample_saved += 1

        processed += 1

        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{len(image_paths)} images")

    avg_conf      = np.mean(confidence_scores) if confidence_scores else 0
    avg_inference = np.mean(inference_times)   if inference_times   else 0
    fps           = 1000 / avg_inference       if avg_inference > 0 else 0
    avg_det_img   = total_detections / max(processed, 1)

    results_dict = {
        "Model"                   : name,
        "Images Tested"           : processed,
        "Total Detections"        : total_detections,
        "Avg Detections/Image"    : round(avg_det_img,    2),
        "Avg Confidence (%)"      : round(avg_conf * 100, 1),
        "Avg Inference (ms)"      : round(avg_inference,  1),
        "FPS"                     : round(fps,             1),
        "Persons detected"        : class_counts["person"],
        "Cars detected"           : class_counts["car"],
        "Buses detected"          : class_counts["bus"],
        "Trucks detected"         : class_counts["truck"],
        "Motorcycles detected"    : class_counts["motorcycle"],
        "Bicycles detected"       : class_counts["bicycle"],
        "Traffic lights detected" : class_counts["traffic light"],
        "Traffic signs detected"  : class_counts["traffic sign"],
    }

    print(f"\nResults for {name} on nuScenes:")
    print(f"{'='*40}")
    for k, v in results_dict.items():
        print(f"  {k:25s}: {v}")
    print(f"{'='*40}")

    return results_dict


# ══════════════════════════════════════════
# GENERATE GRAPHS
# ══════════════════════════════════════════
def generate_graphs(df):
    import matplotlib.pyplot as plt

    metrics = [
        "Avg Confidence (%)",
        "FPS",
        "Avg Detections/Image",
        "Persons detected",
        "Cars detected",
        "Buses detected",
    ]

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    for metric in metrics:
        if metric not in df.columns:
            continue

        plt.figure(figsize=(10, 6))
        bars = plt.bar(
            df.index,
            df[metric],
            color=colors[:len(df)]
        )

        for bar, val in zip(bars, df[metric]):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                str(val),
                ha="center", va="bottom",
                fontsize=12, fontweight="bold"
            )

        plt.title(
            f"Cross-Dataset Test — {metric}\n"
            f"Trained: BDD100K | Tested: nuScenes",
            fontsize=13, fontweight="bold"
        )
        plt.xlabel("Model",  fontsize=12)
        plt.ylabel(metric,   fontsize=12)
        plt.grid(axis="y",   alpha=0.3)
        plt.tight_layout()

        safe = metric.replace(
            "/", "_").replace(" ", "_").replace(
            "(", "").replace(")", "").replace("%", "pct"
        )
        path = os.path.join(OUTPUT_FOLDER, f"{safe}.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Graph saved: {path}")

    # Combined graph
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes      = axes.flatten()

    for idx, metric in enumerate(metrics):
        if metric not in df.columns or idx >= len(axes):
            continue
        axes[idx].bar(df.index, df[metric], color=colors[:len(df)])
        axes[idx].set_title(metric, fontweight="bold")
        axes[idx].set_ylabel(metric)
        axes[idx].grid(axis="y", alpha=0.3)
        for i, v in enumerate(df[metric]):
            axes[idx].text(
                i, v + 0.01, str(v),
                ha="center", fontsize=10
            )

    plt.suptitle(
        "Cross-Dataset Testing — BDD100K → nuScenes",
        fontsize=16, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(OUTPUT_FOLDER, "combined_cross_dataset.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Combined graph saved: {path}")


# ══════════════════════════════════════════
# COMPARE BDD100K VS NUSCENES
# ══════════════════════════════════════════
def compare_datasets(cross_df):
    import matplotlib.pyplot as plt

    bdd_csv = os.path.join(BASE, "evaluation_results_small", "model_comparison_small.csv")

    if not os.path.exists(bdd_csv):
        print("BDD100K results not found — run evaluate_models.py first")
        return

    bdd_df = pd.read_csv(bdd_csv, index_col=0)

    print(f"\n{'='*60}")
    print("  GENERALIZATION ANALYSIS")
    print(f"  BDD100K (trained) vs nuScenes (unseen)")
    print(f"{'='*60}")

    for model in cross_df.index:
        if model not in bdd_df.index:
            continue

        bdd_map = bdd_df.loc[model, "mAP@50"]
        ns_conf = cross_df.loc[model, "Avg Confidence (%)"]
        ns_fps  = cross_df.loc[model, "FPS"]

        print(f"\n{model}:")
        print(f"  BDD100K mAP@50      : {bdd_map}")
        print(f"  nuScenes Avg Conf   : {ns_conf}%")
        print(f"  nuScenes FPS        : {ns_fps}")
        print(f"  Generalizes well    : "
              f"{'✅ Yes' if ns_conf > 50 else '⚠️ Partial'}")

    # Generalization comparison graph
    models = [m for m in cross_df.index if m in bdd_df.index]
    if not models:
        return

    x = np.arange(len(models))
    w = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        x - w/2,
        [bdd_df.loc[m, "mAP@50"] * 100 for m in models],
        w, label="BDD100K mAP@50 (%)",
        color="#2196F3"
    )
    ax.bar(
        x + w/2,
        [cross_df.loc[m, "Avg Confidence (%)"] for m in models],
        w, label="nuScenes Avg Confidence (%)",
        color="#4CAF50"
    )

    for i, m in enumerate(models):
        bdd_val = bdd_df.loc[m, "mAP@50"] * 100
        ns_val  = cross_df.loc[m, "Avg Confidence (%)"]
        ax.text(i - w/2, bdd_val + 0.5, f"{bdd_val:.1f}",
                ha="center", fontsize=10, fontweight="bold")
        ax.text(i + w/2, ns_val + 0.5, f"{ns_val:.1f}",
                ha="center", fontsize=10, fontweight="bold")

    ax.set_title(
        "Model Generalization: BDD100K vs nuScenes\n"
        "Higher nuScenes confidence = Better generalization",
        fontsize=13, fontweight="bold"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score (%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUTPUT_FOLDER, "generalization_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nGeneralization graph saved: {path}")


# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════
if __name__ == "__main__":
    print("="*50)
    print("  CROSS-DATASET TESTING STARTED")
    print("  Trained: BDD100K")
    print("  Testing: nuScenes")
    print("="*50)

    print("\nChecking models:")
    for name, path in MODEL_PATHS.items():
        exists = "✅" if os.path.exists(path) else "❌ NOT FOUND"
        print(f"  {name:10s}: {exists}")

    # Step 1 — Load nuScenes images
    image_paths = load_nuscenes_images()

    if not image_paths:
        print("\nERROR: No nuScenes images found!")
        print("Run preprocess_nuscenes.py first!")
        exit()

    # Step 2 — Test all models
    all_results = []
    for name, path in MODEL_PATHS.items():
        result = test_model(name, path, image_paths)
        if result:
            all_results.append(result)

    if not all_results:
        print("\nNo results generated!")
        exit()

    # Step 3 — Create comparison table
    df = pd.DataFrame(all_results)
    df = df.set_index("Model")

    print(f"\n{'='*70}")
    print("  FINAL CROSS-DATASET RESULTS TABLE")
    print(f"{'='*70}")
    print(df[[
        "Images Tested",
        "Total Detections",
        "Avg Confidence (%)",
        "FPS"
    ]].to_string())
    print(f"{'='*70}")

    # Step 4 — Save results
    csv_path   = os.path.join(OUTPUT_FOLDER, "cross_dataset_results.csv")
    excel_path = os.path.join(OUTPUT_FOLDER, "cross_dataset_results.xlsx")
    df.to_csv(csv_path)
    df.to_excel(excel_path)
    print(f"\nCSV   saved: {csv_path}")
    print(f"Excel saved: {excel_path}")

    # Step 5 — Generate graphs
    print("\nGenerating graphs...")
    generate_graphs(df)

    # Step 6 — Compare with BDD100K
    print("\nGeneralization analysis...")
    compare_datasets(df)

    print("\n" + "="*50)
    print("CROSS-DATASET TESTING COMPLETE!")
    print("="*50)
    print("\nFiles generated:")
    print(f"  cross_dataset_results.csv")
    print(f"  cross_dataset_results.xlsx")
    print(f"  Sample detection images per model")
    print(f"  Individual metric graphs")
    print(f"  combined_cross_dataset.png")
    print(f"  generalization_comparison.png")