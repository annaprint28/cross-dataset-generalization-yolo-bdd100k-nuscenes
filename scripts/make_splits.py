from pathlib import Path

ROOT = Path(r"PATH_TO_DATA")
OUT = Path(r"D:\release\splits")
OUT.mkdir(parents=True, exist_ok=True)
EXT = {".jpg", ".jpeg", ".png"}

for name, folder in {"bdd100k_train": ROOT / "multimodal_dataset/train/images",
                     "bdd100k_val": ROOT / "multimodal_dataset/val/images",
                     "bdd100k_test": ROOT / "multimodal_dataset/test/images"}.items():
    names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in EXT)
    (OUT / f"{name}.txt").write_text("\n".join(names) + "\n")
    print(name, len(names))

nu = sorted(f"{p.parent.name}/{p.name}"
            for p in (ROOT / "processed_nuscenes_yolo/images/val").rglob("*")
            if p.suffix.lower() in EXT)
(OUT / "nuscenes_972_subset.txt").write_text("\n".join(nu) + "\n")
print("nuscenes_972_subset", len(nu))