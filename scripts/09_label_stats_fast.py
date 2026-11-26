"""Fast per-split label statistics using a random sample of files.
Usage: python 09_label_stats_fast.py --root "D:\\Cross-Dataset Analysis\\multimodal_dataset" --n 3000"""
import argparse, os, random
from pathlib import Path
import numpy as np

NAMES = ["person", "car", "bus", "truck", "motorcycle", "bicycle", "traffic light", "traffic sign"]
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=r"PATH_TO_DATA\multimodal_dataset")
ap.add_argument("--n", type=int, default=3000, help="files sampled per split")
a = ap.parse_args()
random.seed(0)

for s in ["train", "val", "test"]:
    d = Path(a.root) / s / "labels"
    names = [f for f in os.listdir(d) if f.endswith(".txt")]
    pick = random.sample(names, min(a.n, len(names)))
    cls, hh, cols = [], [], set()
    for f in pick:
        for line in (d / f).read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cols.add(len(p))
            cls.append(int(p[0]))
            hh.append(float(p[4]) * 640)
    cls, hh = np.array(cls), np.array(hh)
    share = {NAMES[i]: round(100 * float((cls == i).mean()), 2) for i in range(8)}
    print(f"[{s}] sampled={len(pick)} of {len(names)} instances={len(cls)} per_file={len(cls)/len(pick):.2f} "
          f"columns={sorted(cols)} median_box_h_px={np.median(hh):.1f} "
          f"boxes_under_10px={100*float((hh<10).mean()):.1f}%", flush=True)
    print("      class share %:", share, flush=True)