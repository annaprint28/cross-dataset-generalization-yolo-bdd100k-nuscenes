"""Class-balancing ablation: evaluate the four arms on BDD100K val and test (Kaggle).

Arms (YOLOv8n, 10 epochs, seed 42): 01 no balancing, 02 oversampling, 03 class-weighted loss,
04 oversampling + class-weighted loss. Rare classes: bus, motorcycle, bicycle.
Datasets attached: bdd-eval2 (images, labels, test_images, test_labels), Ablation (four arms).
Requires: pip install -U ultralytics
Output: /kaggle/working/ablation_results.csv
"""
import csv, shutil
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from ultralytics import YOLO

EVAL_VAL, EVAL_TEST = True, True      # set EVAL_TEST = False to save about 10 minutes
CLASS_NAMES = ["person", "car", "bus", "truck", "motorcycle", "bicycle",
               "traffic light", "traffic sign"]
RARE = ["bus", "motorcycle", "bicycle"]
KAGGLE_USER = "YOUR_KAGGLE_USERNAME"   # the Kaggle account that owns the datasets
BASE = Path("/kaggle/input/datasets") / KAGGLE_USER
BDD = BASE / "bdd-eval2"
WORK = Path("/kaggle/working")

abl = next((p for p in BASE.iterdir() if p.name.lower() == "ablation"), None)
assert abl, "Ablation dataset not visible: restart the session, reinstall ultralytics, rerun"

# ---------- find the weights of each arm ----------
ARMS = {}
for d in sorted(p for p in abl.iterdir() if p.is_dir()):
    pts = sorted(p for p in d.rglob("*.pt") if "best" in p.name.lower())
    print(f"{d.name}: {[str(p.relative_to(d)) for p in pts]}")
    assert len(pts) == 1, f"expected exactly one *best*.pt in {d.name}, found {len(pts)}"
    ARMS[d.name] = pts[0]
    ay = next(d.rglob("args.yaml"), None)
    if ay:
        keep = ("model:", "data:", "epochs:", "imgsz:", "batch:", "seed:", "lr0:", "optimizer:",
                "pretrained:", "cls:", "box:", "dfl:", "fraction:", "patience:")
        print("   args:", " | ".join(l.strip() for l in ay.read_text().splitlines()
                                     if l.startswith(keep)))
    es = next(d.rglob("experiment_summary.txt"), None)
    if es:
        print("   experiment_summary.txt:\n" + es.read_text())
assert len(ARMS) == 4, f"expected 4 arms, found {len(ARMS)}"


# ---------- flat copies of the evaluation splits ----------
def flat_copy(img_dir, lbl_dir, dst):
    if (dst / "images").exists():
        shutil.rmtree(dst)
    (dst / "images").mkdir(parents=True); (dst / "labels").mkdir(parents=True)
    imgs = sorted(p for p in Path(img_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    lbls = {p.stem: p for p in Path(lbl_dir).rglob("*.txt")}
    def cp(p):
        shutil.copy2(p, dst / "images" / p.name)
        if p.stem in lbls:
            shutil.copy2(lbls[p.stem], dst / "labels" / (p.stem + ".txt"))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(cp, imgs))
    counts = Counter()
    for f in (dst / "labels").glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.strip():
                counts[int(float(line.split()[0]))] += 1
    n_lab = len(list((dst / "labels").glob("*.txt")))
    print(f"{dst.name}: images={len(imgs)}  matching label files={n_lab}  instances={sum(counts.values())}")
    print("   instances per class:", {CLASS_NAMES[i]: counts[i] for i in range(8)})
    (dst / "data.yaml").write_text(
        f"path: {dst.as_posix()}\ntrain: images\nval: images\n\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASS_NAMES)))
    return dst / "data.yaml", counts


SPLITS = {}
if EVAL_VAL:
    SPLITS["val"] = flat_copy(BDD / "images", BDD / "labels", WORK / "abl_val")
if EVAL_TEST:
    SPLITS["test"] = flat_copy(BDD / "test_images", BDD / "test_labels", WORK / "abl_test")

# ---------- evaluate every arm on every split ----------
rows = []
for split, (yaml, counts) in SPLITS.items():
    for arm, w in ARMS.items():
        print("=" * 60, f"\n{split.upper()} | {arm}\n", "=" * 60, sep="")
        m = YOLO(str(w)).val(data=str(yaml), split="val", imgsz=640, batch=16, conf=0.001,
                             iou=0.6, device=0, workers=2, plots=False, verbose=False,
                             project=str(WORK / "abl_runs"), name=f"{split}_{arm[:2]}", exist_ok=True)
        pos = {int(c): i for i, c in enumerate(m.box.ap_class_index)}
        row = {"split": split, "arm": arm, "mAP50": float(m.box.map50),
               "mAP50-95": float(m.box.map), "P": float(m.box.mp), "R": float(m.box.mr)}
        for c, name in enumerate(CLASS_NAMES):
            i = pos.get(c)
            row[f"n_{name}"] = counts[c]
            row[f"AP50_{name}"] = float(m.box.ap50[i]) if i is not None else float("nan")
            row[f"AP50-95_{name}"] = float(m.box.ap[i]) if i is not None else float("nan")
            row[f"R_{name}"] = float(m.box.r[i]) if i is not None else float("nan")
            row[f"P_{name}"] = float(m.box.p[i]) if i is not None else float("nan")
        rows.append(row)
        rare = " | ".join(f"{c}: AP50={row[f'AP50_{c}']:.3f} R={row[f'R_{c}']:.3f}" for c in RARE)
        print(f"{split} {arm[:2]}: mAP50={row['mAP50']:.4f} mAP50-95={row['mAP50-95']:.4f} "
              f"R={row['R']:.3f} || {rare}", flush=True)

out = WORK / "ablation_results.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("\nSaved:", out)
