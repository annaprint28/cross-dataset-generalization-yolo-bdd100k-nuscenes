import pandas as pd
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE = Path(r"PATH_TO_DATA")

BDD_FILE = (
    BASE
    / "bdd_test_evaluation"
    / "bdd100k_test_results.csv"
)

NUSCENES_FILE = (
    BASE
    / "nuscenes_evaluation"
    / "nuscenes_cross_dataset_results.csv"
)

OUTPUT_FILE = (
    BASE
    / "nuscenes_evaluation"
    / "cross_dataset_comparison.csv"
)

CLASS_NAMES = [
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
]

# --------------------------------------------------
# Read BDD100K test results
# --------------------------------------------------
bdd = pd.read_csv(BDD_FILE)
nuscenes = pd.read_csv(NUSCENES_FILE)

# Normalize model names for matching.
bdd["Model"] = bdd["Model"].astype(str).str.strip()
nuscenes["Model"] = nuscenes["Model"].astype(str).str.strip()

if bdd["Model"].duplicated().any():
    raise ValueError("Duplicate model names found in BDD100K results.")

if nuscenes["Model"].duplicated().any():
    raise ValueError("Duplicate model names found in nuScenes results.")

# Check that all six expected models exist.
expected_models = {
    "YOLOv8n",
    "YOLOv8s",
    "YOLOv11n",
    "YOLOv11s",
    "YOLOv12n",
    "YOLOv12s",
}

if set(bdd["Model"]) != expected_models:
    raise ValueError(
        f"Unexpected BDD100K models: {bdd['Model'].tolist()}"
    )

if set(nuscenes["Model"]) != expected_models:
    raise ValueError(
        f"Unexpected nuScenes models: {nuscenes['Model'].tolist()}"
    )

# --------------------------------------------------
# Calculate six-class BDD100K AP50
# --------------------------------------------------
bdd_ap_columns = [f"AP50_{name}" for name in CLASS_NAMES]

missing_bdd_columns = [
    col for col in bdd_ap_columns if col not in bdd.columns
]

if missing_bdd_columns:
    raise ValueError(
        f"Missing BDD100K class AP columns: {missing_bdd_columns}"
    )

# Mean AP50 across the six classes shared with nuScenes.
bdd["BDD100K_SixClass_mAP50"] = bdd[bdd_ap_columns].mean(axis=1)

# Merge using model names.
merged = bdd[
    ["Model", "BDD100K_SixClass_mAP50"]
].merge(
    nuscenes,
    on="Model",
    how="inner",
    validate="one_to_one",
)

if len(merged) != 6:
    raise ValueError(
        f"Expected six matched models, found {len(merged)}."
    )

# --------------------------------------------------
# Create cross-dataset comparison
# --------------------------------------------------
rows = []

for _, row in merged.iterrows():

    bdd_map50 = float(row["BDD100K_SixClass_mAP50"])
    nuscenes_map50 = float(row["mAP50"])

    rows.append({
        "Model": row["Model"],
        "BDD100K_Test_Images": 19997,
        "nuScenes_Images": int(row["Images"]),

        "BDD100K_SixClass_mAP50": bdd_map50,
        "nuScenes_mAP50": nuscenes_map50,

        "mAP50_absolute_drop": bdd_map50 - nuscenes_map50,

        "mAP50_relative_drop_percent": (
            (bdd_map50 - nuscenes_map50) / bdd_map50 * 100
            if bdd_map50 != 0
            else float("nan")
        ),

        "BDD100K_OriginalEightClass_mAP50": float(
            row["mAP50"]
        ) if "mAP50" in bdd.columns else float("nan"),

        "nuScenes_mAP50-95": float(row["mAP50-95"]),
        "nuScenes_Precision": float(row["Precision"]),
        "nuScenes_Recall": float(row["Recall"]),

        **{
            f"nuScenes_AP50_{name}": float(row[f"AP50_{name}"])
            for name in CLASS_NAMES
        },
    })

comparison = pd.DataFrame(rows)

# Round numeric columns for readability.
numeric_columns = comparison.select_dtypes(
    include="number"
).columns

comparison[numeric_columns] = comparison[numeric_columns].round(4)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
comparison.to_csv(OUTPUT_FILE, index=False)

print("=" * 80)
print("CROSS-DATASET COMPARISON CREATED")
print("=" * 80)

print(
    "\nBDD100K values use the six shared classes "
    "from the held-out test evaluation."
)
print(
    "nuScenes values use the six-class, 972-image "
    "validation subset."
)
print(
    "\nNote: The two datasets have different annotation "
    "and projection characteristics."
)
print(
    "The differences are descriptive cross-dataset "
    "performance changes, not proof of domain shift alone."
)

print("\nResults:")
print(comparison.to_string(index=False))

print("\nSaved to:")
print(OUTPUT_FILE)