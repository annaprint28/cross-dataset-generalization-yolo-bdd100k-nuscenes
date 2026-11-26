"""Check BDD100K split integrity (R3, R4). Layout: ROOT/images/{train,val,test}, ROOT/labels/{train,val,test}
Usage: python 01_check_bdd_labels.py --root /path/to/bdd_yolo"""
import argparse, hashlib
from pathlib import Path

IM = {".jpg", ".jpeg", ".png"}
SPL = ["train", "val", "test"]

def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True)
ap.add_argument("--layout", choices=["type_first", "split_first"], default="type_first",
                help="type_first: root/images/train ; split_first: root/train/images (your multimodal_dataset)")
ap.add_argument("--skip_hash", action="store_true", help="skip the slow md5 content check")
ARGS = ap.parse_args(); root = Path(ARGS.root)
def D(kind, s): return root/kind/s if ARGS.layout == "type_first" else root/s/kind

img = {s: {p.stem: p for p in D("images", s).glob("*") if p.suffix.lower() in IM} for s in SPL}
lab = {s: {p.stem: p for p in D("labels", s).glob("*.txt")} for s in SPL}

for s in SPL:
    ni, nl = set(img[s]), set(lab[s])
    empty = sum(1 for p in lab[s].values() if p.stat().st_size == 0)
    print(f"[{s}] images={len(ni)} labels={len(nl)} labels_without_image={len(nl-ni)} "
          f"images_without_label={len(ni-nl)} empty_label_files={empty}")

print("\n-- filename overlap --")
for x, y in [("train","val"), ("train","test"), ("val","test")]:
    print(f"{x}/{y}: {len(set(img[x]) & set(img[y]))}")

if not ARGS.skip_hash:
    print("\n-- identical image content across splits (md5) --")
    H = {s: {md5(p): n for n, p in img[s].items()} for s in SPL}
    for x, y in [("train","val"), ("train","test"), ("val","test")]:
        print(f"{x}/{y}: {len(set(H[x]) & set(H[y]))}")

print("\n-- test labels identical to val/train labels for same filename --")
for other in ["train", "val"]:
    same = sum(1 for n in lab["test"] if n in lab[other] and md5(lab["test"][n]) == md5(lab[other][n]))
    print(f"test vs {other}: {same}")

print("\nIf test labels are not official BDD100K test labels, state their true source in the paper.\n"
      "If any overlap above is > 0, or the source is unclear, re-evaluate on the official val split.")
