"""Compare every label file in folder A (e.g. nusc_nofilter\\labels) with the same-named file anywhere under folder B
(e.g. processed_nuscenes_val). Numeric comparison, tolerant to different decimal precision.
Usage: python 09_compare_labels.py --a nusc_nofilter\\labels --b processed_nuscenes_val"""
import argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--tol", type=float, default=2e-3, help="max abs difference of normalised coordinates")
args = ap.parse_args()

def load(p):
    t = p.read_text().strip()
    if not t: return np.zeros((0, 5))
    a = np.round(np.array([[float(x) for x in l.split()[:5]] for l in t.splitlines()]), 3).reshape(-1, 5)
    return a[np.lexsort((a[:, 4], a[:, 3], a[:, 2], a[:, 1], a[:, 0]))]

A = {p.stem: p for p in Path(args.a).rglob("*.txt")}
B = {}
for p in Path(args.b).rglob("*.txt"): B.setdefault(p.stem, []).append(p)

missing, rowdiff, coorddiff, ok, worst = [], [], [], 0, 0.0
for stem, pa in A.items():
    if stem not in B: missing.append(stem); continue
    a = load(pa); good = False; reason = None
    for pb in B[stem]:
        b = load(pb)
        if a.shape != b.shape: reason = ("rows", stem, a.shape[0], b.shape[0]); continue
        d = float(np.abs(a - b).max()) if len(a) else 0.0
        if d <= args.tol: good = True; worst = max(worst, d); break
        reason = ("coords", stem, d)
    if good: ok += 1
    elif reason[0] == "rows": rowdiff.append(reason)
    else: coorddiff.append(reason)

print(f"files in A: {len(A)} | identical (tol {args.tol}): {ok} | missing in B: {len(missing)} | "
      f"different row count: {len(rowdiff)} | coordinate differences: {len(coorddiff)} | worst accepted diff: {worst:.5f}")
for r in (rowdiff + coorddiff)[:10]: print("  e.g.", r)
print("RESULT:", "ALL LABELS MATCH" if ok == len(A) else "MISMATCHES FOUND")
