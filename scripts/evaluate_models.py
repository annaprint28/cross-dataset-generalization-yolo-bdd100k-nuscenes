import os
import torch
import numpy as np
import pandas as pd
from ultralytics import YOLO

# ══════════════════════════════════════════
# SETTINGS
# ══════════════════════════════════════════
BASE = os.path.dirname(os.path.abspath(__file__))
YAML_FILE = os.path.join(BASE, "bdd100k.yaml")
OUTPUT    = os.path.join(BASE, "evaluation_results")
os.makedirs(OUTPUT, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"

MODEL_PATHS = {
    "YOLOv8n" : os.path.join(BASE, "runs.vn", "YOLOv8n",  "weights", "best.pt"),
    "YOLOv9n" : os.path.join(BASE, "runs.vn", "YOLOv9n",  "weights", "best.pt"),
    "YOLOv11n": os.path.join(BASE, "runs.vn", "YOLOv11n", "weights", "best.pt"),
    "YOLOv12n": os.path.join(BASE, "runs.vn", "YOLOv12n", "weights", "best.pt"),
}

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
# EVALUATE SINGLE MODEL
# ══════════════════════════════════════════
def evaluate_model(name, model_path):
    print(f"\n{'='*50}")
    print(f"  Evaluating {name}")
    print(f"{'='*50}")

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found!")
        print(f"Path: {model_path}")
        print(f"Training not complete yet!")
        return None

    model = YOLO(model_path)
    print(f"Model loaded successfully ✅")

    # ── Run validation on test set ──
    # This is the ONLY speed measurement we use. Ultralytics internally
    # times preprocess / inference / postprocess with proper CUDA
    # synchronization, so these numbers are accurate and reproducible —
    # unlike a hand-rolled Python timing loop with cv2.imread/imdecode,
    # which mixes in disk I/O and async-GPU timing errors.
    print(f"\nRunning validation on test set...")
    try:
        metrics = model.val(
            data    = YAML_FILE,
            imgsz   = 640,
            device  = DEVICE,
            verbose = False,
            split   = "test",
        )
    except Exception as e:
        print(f"ERROR during validation: {e}")
        return None

    # ── Extract accurate speed stats straight from val() ──
    speed          = metrics.speed          # dict: preprocess/inference/postprocess/loss, in ms
    preprocess_ms  = round(speed["preprocess"], 2)
    inference_ms   = round(speed["inference"], 2)
    postprocess_ms = round(speed["postprocess"], 2)
    fps            = round(1000 / inference_ms, 1)   # FPS based on inference time only

    print(f"\nYOLO Speed Stats:")
    print(f"  Preprocess  : {preprocess_ms} ms")
    print(f"  Inference   : {inference_ms} ms  ← used for paper")
    print(f"  Postprocess : {postprocess_ms} ms")
    print(f"  FPS         : {fps}")

    # ── Extract accuracy metrics ──
    map50     = round(float(metrics.box.map50), 3)
    map5095   = round(float(metrics.box.map),   3)
    precision = round(float(metrics.box.mp),    3)
    recall    = round(float(metrics.box.mr),    3)
    f1        = round(
        2 * precision * recall /
        (precision + recall + 1e-9), 3
    )

    # ── Per-class results ──
    per_class = {}
    try:
        if hasattr(metrics.box, 'ap_class_index'):
            for i, cls_idx in enumerate(metrics.box.ap_class_index):
                if cls_idx < len(CLASS_NAMES):
                    cls_name = CLASS_NAMES[cls_idx]
                    per_class[cls_name] = round(float(metrics.box.ap50[i]), 3)
    except Exception as e:
        print(f"Could not extract per-class metrics: {e}")

    results = {
        "Model"          : name,
        "mAP@50"         : map50,
        "mAP@50-95"      : map5095,
        "Precision"      : precision,
        "Recall"         : recall,
        "F1-Score"       : f1,
        "FPS"            : fps,
        "Inference(ms)"  : inference_ms,
        "Preprocess(ms)" : preprocess_ms,
        "Postprocess(ms)": postprocess_ms,
    }

    print(f"\nResults for {name}:")
    print(f"{'='*40}")
    for k, v in results.items():
        print(f"  {k:20s}: {v}")
    print(f"{'='*40}")

    if per_class:
        print(f"\nPer-class AP@50 for {name}:")
        for cls, ap in per_class.items():
            bar = "█" * int(ap * 20)
            print(f"  {cls:20s}: {ap:.3f} {bar}")

    return results, per_class


# ══════════════════════════════════════════
# GENERATE GRAPHS
# ══════════════════════════════════════════
def generate_graphs(df):
    import matplotlib.pyplot as plt

    metrics_list = [
        "mAP@50",
        "mAP@50-95",
        "Precision",
        "Recall",
        "F1-Score",
        "FPS",
    ]

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    for metric in metrics_list:
        if metric not in df.columns:
            continue

        plt.figure(figsize=(10, 6))
        bars = plt.bar(df.index, df[metric], color=colors[:len(df)])

        for bar, val in zip(bars, df[metric]):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                str(val),
                ha="center", va="bottom",
                fontsize=12, fontweight="bold"
            )

        plt.title(f"{metric} Comparison — YOLO Models on BDD100K",
                  fontsize=14, fontweight="bold")
        plt.xlabel("Model", fontsize=12)
        plt.ylabel(metric, fontsize=12)
        plt.ylim(0, max(df[metric]) * 1.2)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        safe = metric.replace("@", "_").replace("-", "_").replace(" ", "_")
        path = os.path.join(OUTPUT, f"{safe}_comparison.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Graph saved: {path}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(metrics_list):
        if metric not in df.columns:
            continue
        axes[idx].bar(df.index, df[metric], color=colors[:len(df)])
        axes[idx].set_title(metric, fontweight="bold")
        axes[idx].set_ylabel(metric)
        axes[idx].grid(axis="y", alpha=0.3)
        for i, v in enumerate(df[metric]):
            axes[idx].text(i, v + 0.005, str(v), ha="center", fontsize=10)

    plt.suptitle("YOLO Model Comparison on BDD100K", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT, "combined_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Combined graph saved: {path}")


# ══════════════════════════════════════════
# GENERATE PER CLASS GRAPH
# ══════════════════════════════════════════
def generate_per_class_graph(all_per_class):
    import matplotlib.pyplot as plt

    if not all_per_class:
        return

    all_classes = set()
    for per_class in all_per_class.values():
        all_classes.update(per_class.keys())
    classes = sorted(list(all_classes))

    x      = np.arange(len(classes))
    width  = 0.2
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    fig, ax = plt.subplots(figsize=(16, 7))

    for i, (model, per_class) in enumerate(all_per_class.items()):
        values = [per_class.get(cls, 0) for cls in classes]
        ax.bar(x + i * width, values, width, label=model, color=colors[i % len(colors)])

    ax.set_title("Per-Class AP@50 Comparison — All YOLO Models",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_ylabel("AP@50")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUTPUT, "per_class_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Per-class graph saved: {path}")


# ══════════════════════════════════════════
# PRINT SUMMARY TABLE
# ══════════════════════════════════════════
def print_summary(df):
    print(f"\n{'='*70}")
    print("  FINAL COMPARISON TABLE")
    print(f"{'='*70}")
    print(df.to_string())
    print(f"{'='*70}")

    print(f"\nBest model by mAP@50   : {df['mAP@50'].idxmax()}")
    print(f"Best model by FPS      : {df['FPS'].idxmax()}")
    print(f"Best model by F1-Score : {df['F1-Score'].idxmax()}")
    print(f"Best model by Precision: {df['Precision'].idxmax()}")
    print(f"Best model by Recall   : {df['Recall'].idxmax()}")

    print(f"\nRecommended for paper:")
    best_map = df['mAP@50'].idxmax()
    best_fps = df['FPS'].idxmax()
    print(f"  Best accuracy  : {best_map}")
    print(f"  Best speed     : {best_fps}")
    print(f"  Best for edge  : {best_fps} (highest FPS)")


# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════
if __name__ == "__main__":
    print("="*50)
    print("  MODEL EVALUATION STARTED")
    print("="*50)
    print(f"Device  : {'GPU' if DEVICE == 0 else 'CPU'}")
    print(f"Dataset : BDD100K test set")
    print(f"YAML    : {YAML_FILE}")
    print(f"\nModels to evaluate:")
    for name, path in MODEL_PATHS.items():
        exists = "✅" if os.path.exists(path) else "❌ NOT FOUND"
        print(f"  {name:10s}: {exists}")

    all_results   = []
    all_per_class = {}

    for name, path in MODEL_PATHS.items():
        output = evaluate_model(name, path)
        if output:
            results, per_class = output
            all_results.append(results)
            if per_class:
                all_per_class[name] = per_class

    if not all_results:
        print("\nNo results — make sure training is complete!")
        exit()

    df = pd.DataFrame(all_results)
    df = df.set_index("Model")

    print_summary(df)

    csv_path   = os.path.join(BASE, "model_comparison.csv")
    excel_path = os.path.join(BASE, "model_comparison.xlsx")
    df.to_csv(csv_path)
    df.to_excel(excel_path)
    print(f"\nCSV   saved: {csv_path}")
    print(f"Excel saved: {excel_path}")

    print("\nGenerating graphs...")
    generate_graphs(df)
    generate_per_class_graph(all_per_class)

    print("\n" + "="*50)
    print("EVALUATION COMPLETE!")
    print("="*50)
    print("\nFiles generated:")
    print(f"  model_comparison.csv")
    print(f"  model_comparison.xlsx")
    print(f"  evaluation_results/")
    print(f"    individual metric graphs")
    print(f"    combined_comparison.png")
    print(f"    per_class_comparison.png")