"""Check for duplicated label CONTENT across and within train/val/test, plus exact duplicate images.
Usage: python 10_check_label_duplicates.py --root "D:\\Cross-Dataset Analysis\\multimodal_dataset" """
import argparse, hashlib
from pathlib import Path
from collections import defaultdict

SPL = ["train", "val", "test"]
IM = {".jpg", ".jpeg", ".png"}

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=r"PATH_TO_DATA\multimodal_dataset")
ap.add_argument("--min_boxes", type=int, default=3,
                help="ignore labels with fewer boxes (tiny labels can match by chance)")
ap.add_argument("--skip_images", action="store_true", help="skip the image-content check")
a = ap.parse_args()
root = Path(a.root)


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


# ---------- 1. label content ----------
H = {}  # split -> {hash: [stems]}
for s in SPL:
    d = defaultdict(list)
    skipped = 0
    for p in (root / s / "labels").glob("*.txt"):
        lines = sorted(l.strip() for l in p.read_text().splitlines() if l.strip())
        if len(lines) < a.min_boxes:
            skipped += 1
            continue
        d[md5_bytes("\n".join(lines).encode())].append(p.stem)
    H[s] = d
    print(f"[{s}] labels checked={sum(len(v) for v in d.values())} skipped(<{a.min_boxes} boxes)={skipped}")

print("\n-- duplicated label content WITHIN a split (files involved) --")
for s in SPL:
    n = sum(len(v) for v in H[s].values() if len(v) > 1)
    print(f"{s}: {n}")

print("\n-- label content shared ACROSS splits (files in first split whose content also appears in second) --")
for x, y in [("test", "train"), ("test", "val"), ("val", "train")]:
    shared = set(H[x]) & set(H[y])
    n = sum(len(H[x][h]) for h in shared)
    print(f"{x} in {y}: {n}")
    for h in list(shared)[:5]:
        print(f"    e.g. {x}/{H[x][h][0]}  ==  {y}/{H[y][h][0]}")

# ---------- 2. exact duplicate images (size first, hash only on size collisions) ----------
if not a.skip_images:
    print("\n-- exact duplicate images across splits --")
    by_size = defaultdict(list)
    for s in SPL:
        for p in (root / s / "images").glob("*"):
            if p.suffix.lower() in IM:
                by_size[p.stat().st_size].append((s, p))
    by_hash = defaultdict(list)
    for items in by_size.values():
        if len(items) > 1:
            for s, p in items:
                by_hash[md5_bytes(p.read_bytes())].append((s, p.stem))
    cross = {h: v for h, v in by_hash.items() if len({s for s, _ in v}) > 1}
    print(f"image content shared by more than one split: {len(cross)} groups")
    for v in list(cross.values())[:5]:
        print("    e.g.", v)

print("\nDone.")