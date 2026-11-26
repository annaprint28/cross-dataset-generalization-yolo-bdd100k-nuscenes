"""YOLOv8n + DANN on nuScenes, drive-level held-out test, fixed step budget (Kaggle).

Run make_dann_splits.py first (writes /kaggle/working/splits/*.txt).
Datasets attached: bdd-eval2 (BDD100K train images/labels + 8n_best.pt), nuscenes.
Reported runs: RUNS = [(1, 0.1, 42), (1, 0.0, 42)], MAX_ITERS = 1000, SMOKE = False.
lambda = 0.0 is the control run (same training, no adversarial effect).
"""
import csv, gc, random, shutil, time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from ultralytics import YOLO

# ======================= SETTINGS =======================
SMOKE = False         # True = 50-step test of the whole pipeline
MAX_ITERS = 1000      # training steps per run (batch 8 BDD + 8 nuScenes)
RUNS = [(1, 0.1, 42), (1, 0.0, 42)]   # (test drive 1..4, lambda, seed)
# ========================================================
BATCH_SIZE, IMG_SIZE, WORKERS = 8, 640, 2
CLASS_NAMES = ["person", "car", "bus", "truck", "motorcycle", "bicycle",
               "traffic light", "traffic sign"]
KAGGLE_USER = "YOUR_KAGGLE_USERNAME"   # the Kaggle account that owns the datasets
BASE = Path("/kaggle/input/datasets") / KAGGLE_USER
BDD_IMAGES = BASE / "bdd-eval2/train_images/images"
BDD_LABELS = BASE / "bdd-eval2/train_labels/labels"
SRC_W = BASE / "bdd-eval2/8n_best.pt"
NU = BASE / "nuscenes"
SPLITS = Path("/kaggle/working/splits")
WORK = Path("/kaggle/working")
RESULTS = WORK / ("dann_results_SMOKE.csv" if SMOKE else "dann_results.csv")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def letterbox(image, size=640):
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    px, py = (size - nw) / 2, (size - nh) / 2
    left, top = int(round(px - 0.1)), int(round(py - 0.1))
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, px, py


class BDDSource(Dataset):
    def __init__(self):
        self.images = sorted(p for p in BDD_IMAGES.iterdir()
                             if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        print(f"BDD source images: {len(self.images):,}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        p = self.images[i]
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img, scale, px, py = letterbox(img, IMG_SIZE)
        labels = []
        lp = BDD_LABELS / f"{p.stem}.txt"
        if lp.exists():
            for line in lp.read_text().splitlines():
                v = line.split()
                if len(v) != 5:
                    continue
                c, xc, yc, bw, bh = map(float, v)
                labels.append([c, (xc * w * scale + px) / IMG_SIZE,
                               (yc * h * scale + py) / IMG_SIZE,
                               bw * w * scale / IMG_SIZE, bh * h * scale / IMG_SIZE])
        x = torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1) / 255.0)
        y = torch.tensor(labels, dtype=torch.float32) if labels else torch.zeros((0, 5))
        return x, y


class Target(Dataset):
    def __init__(self, paths):
        self.paths = paths
        print(f"nuScenes adaptation images: {len(paths):,}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)
        img, *_ = letterbox(img, IMG_SIZE)
        return torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1) / 255.0)


def source_collate(batch):
    imgs, cls, boxes, bidx = [], [], [], []
    for i, (img, lab) in enumerate(batch):
        imgs.append(img)
        if len(lab):
            cls.append(lab[:, 0:1]); boxes.append(lab[:, 1:5])
            bidx.append(torch.full((len(lab), 1), float(i)))
    return {"img": torch.stack(imgs),
            "cls": torch.cat(cls) if cls else torch.zeros((0, 1)),
            "bboxes": torch.cat(boxes) if boxes else torch.zeros((0, 4)),
            "batch_idx": torch.cat(bidx) if bidx else torch.zeros((0, 1))}


class GRLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DomainClassifier(nn.Module):
    def __init__(self, ch=256):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch, 128),
                                 nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x)


def nu_path(stem):
    cam = stem.split("__")[1]
    return NU / cam / f"{stem}.jpg", NU / "labels" / cam / f"{stem}.txt"


def read_stems(f):
    return [Path(l.strip().replace("\\", "/")).stem for l in f.read_text().splitlines() if l.strip()]


def build_eval_folder(stems, heldout):
    d = WORK / f"eval_heldout{heldout}"
    shutil.rmtree(d, ignore_errors=True)
    (d / "images").mkdir(parents=True); (d / "labels").mkdir(parents=True)
    boxes = 0
    for s in stems:
        img, lab = nu_path(s)
        assert img.is_file() and lab.is_file(), f"missing {s}"
        shutil.copy2(img, d / "images" / img.name); shutil.copy2(lab, d / "labels" / lab.name)
        boxes += sum(1 for l in lab.read_text().splitlines() if l.strip())
    (d / "data.yaml").write_text(
        f"path: {d.as_posix()}\ntrain: images\nval: images\n\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASS_NAMES)))
    print(f"held-out test images: {len(stems)}  boxes: {boxes}")
    return d / "data.yaml"


def evaluate(yolo, yaml, name):
    m = yolo.val(data=str(yaml), split="val", imgsz=640, batch=16, conf=0.001, iou=0.6,
                 device=0, workers=2, project=str(WORK / "dann_eval_runs"), name=name,
                 exist_ok=True, plots=False, verbose=False)
    ap = {int(c): float(a) for c, a in zip(m.box.ap_class_index, m.box.ap50)}
    return {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
            "P": float(m.box.mp), "R": float(m.box.mr),
            **{f"AP50_{CLASS_NAMES[i]}": ap.get(i, float("nan")) for i in range(6)}}


COLS = (["run", "model", "heldout", "lambda", "seed", "iters", "mAP50", "mAP50-95", "P", "R"]
        + [f"AP50_{c}" for c in CLASS_NAMES[:6]])


def write_rows(rows):
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerows(rows)


def one_run(heldout, lam, seed, iters, source_cache):
    tag = f"heldout{heldout}_lam{lam}_seed{seed}_it{iters}"
    print("\n" + "=" * 70 + f"\nRUN {tag}\n" + "=" * 70)
    set_seed(seed)
    adapt = read_stems(SPLITS / f"adaptation_heldout{heldout}.txt")
    test = read_stems(SPLITS / f"evaluation_heldout{heldout}.txt")
    assert not ({s.split("__")[0] for s in adapt} & {s.split("__")[0] for s in test}), "shared drive"
    print("test drive:", sorted({s.split("__")[0] for s in test}))
    eval_yaml = build_eval_folder(test, heldout)

    if heldout not in source_cache:
        source_cache[heldout] = evaluate(YOLO(str(SRC_W)), eval_yaml, f"source_heldout{heldout}")
        write_rows([{"run": f"heldout{heldout}_source", "model": "source_only", "heldout": heldout,
                     "lambda": "", "seed": "", "iters": 0, **source_cache[heldout]}])
        print(f"source-only: mAP50={source_cache[heldout]['mAP50']:.4f} "
              f"mAP50-95={source_cache[heldout]['mAP50-95']:.4f}")

    yolo = YOLO(str(SRC_W))
    model = yolo.model.to("cuda")
    for p in model.parameters():
        p.requires_grad = True
    model.train()
    if isinstance(model.args, dict):
        model.args = SimpleNamespace(**model.args)
    model.args.box, model.args.cls, model.args.dfl = 7.5, 0.5, 1.5

    feats = {}
    hook = model.model[21].register_forward_hook(lambda m, i, o: feats.__setitem__("x", o))
    with torch.no_grad():
        model(torch.zeros((1, 3, IMG_SIZE, IMG_SIZE), device="cuda"))
    assert feats["x"].ndim == 4 and feats["x"].shape[1] == 256, feats["x"].shape

    domain = DomainClassifier(256).cuda()
    g = torch.Generator(); g.manual_seed(seed)
    src_dl = DataLoader(BDDSource(), batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS,
                        pin_memory=True, drop_last=True, collate_fn=source_collate,
                        persistent_workers=True, generator=g)
    tgt_dl = DataLoader(Target([nu_path(s)[0] for s in adapt]), batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=WORKERS, pin_memory=True, drop_last=True,
                        persistent_workers=True, generator=g)
    opt = torch.optim.AdamW(list(model.parameters()) + list(domain.parameters()),
                            lr=1e-4, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    tgt_it = iter(tgt_dl)
    step, sd, sm, cnt, t0 = 0, 0.0, 0.0, 0, time.time()

    while step < iters:
        for sb in src_dl:
            if step >= iters:
                break
            try:
                timg = next(tgt_it)
            except StopIteration:
                tgt_it = iter(tgt_dl); timg = next(tgt_it)
            sb["img"] = sb["img"].cuda(non_blocking=True)
            timg = timg.cuda(non_blocking=True)
            model.train(); domain.train()
            opt.zero_grad(set_to_none=True)
            feats.clear()
            preds = model(sb["img"])
            sfeat = feats["x"]
            det, _ = model.loss(sb, preds=preds)
            det = det.sum() if det.ndim > 0 else det
            feats.clear()
            model(timg)
            tfeat = feats["x"]
            sl = domain(GRLFn.apply(sfeat, lam))
            tl = domain(GRLFn.apply(tfeat, lam))
            dom = 0.5 * (bce(sl, torch.zeros_like(sl)) + bce(tl, torch.ones_like(tl)))
            (det + dom).backward()
            opt.step()
            step += 1; cnt += 1; sd += det.item(); sm += dom.item()
            if step % 250 == 0 or step == iters:
                el = (time.time() - t0) / 60
                print(f"  step {step}/{iters} | det {sd/cnt:.2f} | dom {sm/cnt:.4f} | "
                      f"{el:.1f} min | ETA {el/step*(iters-step):.1f} min", flush=True)
                sd = sm = 0.0; cnt = 0

    hook.remove()
    sd_path = WORK / f"dann_{tag}.pt"
    torch.save(model.state_dict(), sd_path)
    del model, opt, domain, src_dl, tgt_dl, tgt_it
    gc.collect(); torch.cuda.empty_cache()

    adapted = YOLO(str(SRC_W))
    print("load_state_dict:", adapted.model.load_state_dict(
        torch.load(sd_path, map_location="cpu"), strict=True))
    r = evaluate(adapted, eval_yaml, f"{tag}_adapted")
    write_rows([{"run": tag, "model": "adapted", "heldout": heldout, "lambda": lam,
                 "seed": seed, "iters": iters, **r}])
    s = source_cache[heldout]
    print(f"RESULT {tag}\n  source-only mAP50={s['mAP50']:.4f}  adapted mAP50={r['mAP50']:.4f}  "
          f"change={r['mAP50']-s['mAP50']:+.4f}\n  adapted mAP50-95={r['mAP50-95']:.4f} "
          f"(source {s['mAP50-95']:.4f})", flush=True)
    sd_path.unlink(missing_ok=True)


def main():
    assert torch.cuda.is_available(), "Turn the GPU on in Kaggle settings"
    assert SPLITS.exists(), "Run make_dann_splits.py first (folder /kaggle/working/splits is missing)"
    print("GPU:", torch.cuda.get_device_name(0), "| ultralytics", __import__("ultralytics").__version__,
          "| torch", torch.__version__)
    runs, iters = ([(RUNS[0][0], 0.1, 42)], 50) if SMOKE else (RUNS, MAX_ITERS)
    cache = {}
    t0 = time.time()
    for h, lam, seed in runs:
        one_run(h, lam, seed, iters, cache)
        print(f"total time so far: {(time.time()-t0)/60:.1f} min")
    print("\nAll finished. Results file:", RESULTS)
    print(open(RESULTS).read())


main()
