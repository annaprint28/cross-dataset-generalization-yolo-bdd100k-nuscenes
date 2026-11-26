"""(A) nuScenes: keyframe bootstrap + within-size paired differences, six models.
   (B) Class-balancing ablation: bootstrap CIs and paired differences for the four arms on BDD100K val.

Run on Kaggle (GPU). Requires: pip install -U ultralytics
Datasets attached: nuscenes, bdd-eval2 (BDD100K val + the six best.pt), Ablation (four arms).
Outputs: /kaggle/working/ci_results/*.csv
"""
import csv, gc, itertools, pickle, shutil, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

N_NU, N_ABL, SEED = 1000, 300, 0       # bootstrap replicates (nuScenes, ablation)
CLASS_NAMES = ["person", "car", "bus", "truck", "motorcycle", "bicycle", "traffic light", "traffic sign"]
RARE = [2, 4, 5]
METRICS = ["mAP50", "mAP50-95", "R", "AP50_bus", "AP50_motorcycle", "AP50_bicycle",
           "R_bus", "R_motorcycle", "R_bicycle"]
KAGGLE_USER = "YOUR_KAGGLE_USERNAME"   # the Kaggle account that owns the datasets
BASE = Path("/kaggle/input/datasets") / KAGGLE_USER
WORK = Path("/kaggle/working"); OUT = WORK / "ci_results"; OUT.mkdir(exist_ok=True)
SRC = BASE / "bdd-eval2"
DEV = 0 if torch.cuda.is_available() else "cpu"
IMG_EXT = {".jpg", ".jpeg", ".png"}


def to_np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def make_yaml(folder, path):
    path.write_text(f"path: {folder.as_posix()}\ntrain: images\nval: images\n\nnames:\n"
                    + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASS_NAMES)))
    return path


def run_model(weights, yaml, name):
    """Run Ultralytics validation and capture its own per-image TP statistics."""
    recs = []
    model = YOLO(str(weights))

    def on_start(v):
        orig_update, orig_um, st = v.metrics.update_stats, v.update_metrics, {"f": [], "i": 0}

        def um(preds, batch):
            st["f"] = list(batch["im_file"]); st["i"] = 0
            return orig_um(preds, batch)

        def us(stat):
            f = st["f"][st["i"]]; st["i"] += 1
            recs.append((Path(f).stem, {k: to_np(stat[k]) for k in ("tp", "conf", "pred_cls", "target_cls")}))
            return orig_update(stat)

        v.update_metrics, v.metrics.update_stats = um, us

    model.add_callback("on_val_start", on_start)
    m = model.val(data=str(yaml), split="val", imgsz=640, batch=16, conf=0.001, iou=0.6, device=DEV,
                  workers=2, project=str(WORK / "ci_val"), name=name, exist_ok=True, plots=False, verbose=False)
    return recs, float(m.box.map50), float(m.box.map), float(m.box.mr)


def pack(recs, cluster_of):
    stems = [r[0] for r in recs]
    tp = np.concatenate([r[1]["tp"].reshape(-1, 10) for r in recs])
    conf = np.concatenate([r[1]["conf"].reshape(-1) for r in recs])
    pcls = np.concatenate([r[1]["pred_cls"].reshape(-1) for r in recs])
    tcls = np.concatenate([r[1]["target_cls"].reshape(-1) for r in recs])
    po = np.cumsum([0] + [len(r[1]["conf"].reshape(-1)) for r in recs])
    to = np.cumsum([0] + [len(r[1]["target_cls"].reshape(-1)) for r in recs])
    groups = {}
    for i, s in enumerate(stems):
        groups.setdefault(cluster_of(s), []).append(i)
    cl = [groups[k] for k in sorted(groups)]
    pk = dict(stems=stems, tp=tp, conf=conf, pcls=pcls, tcls=tcls)
    pk["p_rows"] = [np.concatenate([np.arange(po[i], po[i + 1]) for i in c]) for c in cl]
    pk["t_rows"] = [np.concatenate([np.arange(to[i], to[i + 1]) for i in c]) for c in cl]
    return pk


def metrics(pk, sample):
    pi = np.concatenate([pk["p_rows"][k] for k in sample])
    ti = np.concatenate([pk["t_rows"][k] for k in sample])
    out = ap_per_class(pk["tp"][pi], pk["conf"][pi], pk["pcls"][pi], pk["tcls"][ti], plot=False)
    r, ap, uc = out[3], out[5], out[6]
    idx = {int(c): i for i, c in enumerate(uc)}
    v = [ap[:, 0].mean(), ap.mean(), r.mean()]
    v += [ap[idx[c], 0] if c in idx else np.nan for c in RARE]
    v += [r[idx[c]] if c in idx else np.nan for c in RARE]
    return np.array(v)


def analyse(tag, packs, points, n_boot):
    names = list(packs); K = len(next(iter(packs.values()))["p_rows"])
    print(f"\n[{tag}] clusters={K}")
    for n in names:                                   # sanity: full-data metrics == validator
        v = metrics(packs[n], list(range(K)))
        assert abs(v[0] - points[n][0]) < 1e-4 and abs(v[1] - points[n][1]) < 1e-4, f"mismatch {n}"
        print(f"  sanity {n}: mAP50 {v[0]:.4f} / mAP50-95 {v[1]:.4f} match the validator; "
              f"recall {v[2]:.4f} (validator {points[n][2]:.4f})")
    rng = np.random.default_rng(SEED)
    res = {n: np.zeros((n_boot, len(METRICS))) for n in names}
    pt = {n: metrics(packs[n], list(range(K))) for n in names}
    t0 = time.time()
    for b in range(n_boot):
        s = rng.integers(0, K, K)
        for n in names:
            res[n][b] = metrics(packs[n], s)
        if (b + 1) % 50 == 0:
            el = (time.time() - t0) / 60
            print(f"  replicate {b+1}/{n_boot} | {el:.1f} min | ETA {el/(b+1)*(n_boot-b-1):.1f} min", flush=True)
    with open(OUT / f"{tag}_summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "metric", "point", "boot_sd", "ci95_lo", "ci95_hi"])
        for n in names:
            for j, mn in enumerate(METRICS):
                x = res[n][:, j]
                w.writerow([n, mn, f"{pt[n][j]:.4f}", f"{np.nanstd(x, ddof=1):.4f}",
                            f"{np.nanpercentile(x, 2.5):.4f}", f"{np.nanpercentile(x, 97.5):.4f}"])
    pairs = {}
    with open(OUT / f"{tag}_paired.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["A", "B", "metric", "diff(A-B)", "ci95_lo", "ci95_hi", "P(A>B)"])
        for a, bn in itertools.combinations(names, 2):
            for j, mn in enumerate(METRICS):
                d = res[a][:, j] - res[bn][:, j]
                row = (pt[a][j] - pt[bn][j], np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5), np.nanmean(d > 0))
                pairs[(a, bn, mn)] = row
                w.writerow([a, bn, mn] + [f"{x:+.4f}" if i < 3 else f"{x:.3f}" for i, x in enumerate(row)])
    return pt, res, pairs


# =================== (A) nuScenes, six models, keyframe clusters ===================
NU_IN = next(p for p in Path("/kaggle/input").rglob("CAM_FRONT") if p.parent.name == "nuscenes").parent
NU = WORK / "nu"; shutil.rmtree(NU, ignore_errors=True)
(NU / "images").mkdir(parents=True); (NU / "labels").mkdir(parents=True)
n_img = 0
for cam in ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]:
    for img in sorted(p for p in (NU_IN / cam).iterdir() if p.suffix.lower() in IMG_EXT):
        shutil.copy2(img, NU / "images" / img.name)
        shutil.copy2(NU_IN / "labels" / cam / (img.stem + ".txt"), NU / "labels" / (img.stem + ".txt"))
        n_img += 1
print("nuScenes images:", n_img, "(expect 972)")
nu_yaml = make_yaml(NU, WORK / "nu.yaml")
nu_models = {"YOLOv8n": "8n_best.pt", "YOLOv8s": "8s_best.pt", "YOLOv11n": "11n_best.pt",
             "YOLOv11s": "11s_best.pt", "YOLOv12n": "12n_best.pt", "YOLOv12s": "12s_best.pt"}


def keyframe(stem):
    log, cam, ts = stem.split("__")
    return (log, int(ts) // 500000)


packs, points = {}, {}
for name, wf in nu_models.items():
    print("=" * 50, "\nnuScenes", name)
    recs, v50, v5095, mr = run_model(SRC / wf, nu_yaml, f"nu_{name}")
    assert len(recs) == n_img
    packs[name] = pack(recs, keyframe); points[name] = (v50, v5095, mr)
    del recs; gc.collect()
pt, res, pairs = analyse("nuscenes_keyframe", packs, points, N_NU)

print("\n=== nuScenes: within-size paired differences, mAP50 (95% CI, P(A>B)) ===")
for a, b in [("YOLOv8n", "YOLOv11n"), ("YOLOv8n", "YOLOv12n"), ("YOLOv11n", "YOLOv12n"),
             ("YOLOv8s", "YOLOv11s"), ("YOLOv8s", "YOLOv12s"), ("YOLOv11s", "YOLOv12s")]:
    d, lo, hi, p = pairs[(a, b, "mAP50")]
    print(f"  {a} - {b}: {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]  P(A>B)={p:.3f}")
del packs; gc.collect()

# =================== (B) Ablation arms on BDD100K val ===================
abl = next(p for p in BASE.iterdir() if p.name.lower() == "ablation")
ARMS = {}
for d in sorted(p for p in abl.iterdir() if p.is_dir()):
    pts = sorted(p for p in d.rglob("*.pt") if "best" in p.name.lower())
    assert len(pts) == 1, f"{d.name}: {pts}"
    ARMS[d.name[:2]] = pts[0]
print("\nablation weights:", {k: v.name for k, v in ARMS.items()})

VAL = WORK / "abl_val"; shutil.rmtree(VAL, ignore_errors=True)
(VAL / "images").mkdir(parents=True); (VAL / "labels").mkdir(parents=True)
lbls = {p.stem: p for p in (SRC / "labels").rglob("*.txt")}
imgs = sorted(p for p in (SRC / "images").rglob("*") if p.suffix.lower() in IMG_EXT)


def cp(p):
    shutil.copy2(p, VAL / "images" / p.name)
    if p.stem in lbls:
        shutil.copy2(lbls[p.stem], VAL / "labels" / (p.stem + ".txt"))


with ThreadPoolExecutor(16) as ex:
    list(ex.map(cp, imgs))
print("val images:", len(imgs), "(expect 9999)")
val_yaml = make_yaml(VAL, WORK / "abl_val.yaml")

packs, points = {}, {}
for arm, w in ARMS.items():
    print("=" * 50, "\nablation arm", arm)
    recs, v50, v5095, mr = run_model(w, val_yaml, f"abl_{arm}")
    assert len(recs) == len(imgs)
    packs[arm] = pack(recs, lambda s: s)             # each image is its own cluster
    points[arm] = (v50, v5095, mr)
    del recs; gc.collect()
pt, res, pairs = analyse("ablation_val", packs, points, N_ABL)

print("\n=== Ablation (val): point estimate and 95% CI per arm ===")
for arm in ARMS:
    s = []
    for mn in ["mAP50", "AP50_motorcycle", "AP50_bicycle", "R_motorcycle", "R_bicycle"]:
        j = METRICS.index(mn); x = res[arm][:, j]
        s.append(f"{mn} {pt[arm][j]:.3f} [{np.nanpercentile(x,2.5):.3f},{np.nanpercentile(x,97.5):.3f}]")
    print(f"  arm {arm}: " + " | ".join(s))
print("\n=== Ablation (val): key paired differences (A - B) ===")
for a, b in [("02", "01"), ("03", "01"), ("04", "01"), ("04", "02")]:
    for mn in ["mAP50", "R_motorcycle", "R_bicycle", "R_bus"]:
        d, lo, hi, p = pairs[(a, b, mn)] if (a, b, mn) in pairs else pairs[(b, a, mn)]
        if (a, b, mn) not in pairs:
            d, lo, hi, p = -d, -hi, -lo, 1 - p
        print(f"  {a} - {b} {mn:12s}: {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]  P(A>B)={p:.3f}")
print("\nSaved CSVs in", OUT)
