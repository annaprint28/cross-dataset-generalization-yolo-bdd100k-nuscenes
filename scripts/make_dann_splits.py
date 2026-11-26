"""Build drive-level adaptation / evaluation splits for the DANN experiment (Kaggle).

nuScenes subset = 972 images from 4 recordings (drives). For each drive k, the drive is held out as the
evaluation set and the other three drives form the (unlabelled) adaptation set, so no drive appears in
both sets. Output: /kaggle/working/splits/{adaptation,evaluation}_heldout{1-4}.txt (image stems).

The input lists (adaptation.txt + evaluation.txt of the original image-level split) only serve to
enumerate the same 972 images; they are in splits/ of this repository as dann_*.txt after running this.
"""
from pathlib import Path

KAGGLE_USER = "YOUR_KAGGLE_USERNAME"   # the Kaggle account that owns the datasets
P = Path("/kaggle/input/datasets") / KAGGLE_USER / "dann-project"
OUT = Path("/kaggle/working/splits")
OUT.mkdir(parents=True, exist_ok=True)

lines = [l.strip() for f in ("adaptation.txt", "evaluation.txt")
         for l in (P / f).read_text().splitlines() if l.strip()]
print("photos in old splits:", len(lines))


def info(line):
    stem = Path(line.replace("\\", "/")).stem
    log, cam, ts = stem.split("__")
    return log, cam, stem


items = [(l, *info(l)) for l in lines]
logs = sorted(set(i[1] for i in items))
for k, held in enumerate(logs, 1):
    adapt = [i[3] for i in items if i[1] != held]
    test = [i[3] for i in items if i[1] == held]
    (OUT / f"adaptation_heldout{k}.txt").write_text("\n".join(adapt) + "\n")
    (OUT / f"evaluation_heldout{k}.txt").write_text("\n".join(test) + "\n")
    print(f"split {k}: test drive={held} | adaptation={len(adapt)} | evaluation={len(test)}")

for k in range(1, 5):
    a = {l.split("__")[0] for l in (OUT / f"adaptation_heldout{k}.txt").read_text().split()}
    e = {l.split("__")[0] for l in (OUT / f"evaluation_heldout{k}.txt").read_text().split()}
    assert not (a & e)
print("checked: no drive is in both sets")
