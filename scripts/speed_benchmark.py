"""Inference-speed benchmark (Kaggle Tesla T4, FP32, 640x640).

Timing boundaries (batch 1, per image, CUDA-synchronised):
  pre   = letterbox resize, BGR->RGB, host-to-GPU copy, normalisation
  model = forward pass of the fused model
  nms   = confidence 0.25, IoU 0.45
Image decoding from disk is excluded (100 nuScenes CAM_FRONT images preloaded in RAM).
Protocol: 50 warm-up runs, 300 timed images; batch-16 throughput over 30 timed batches
after 10 warm-up batches.
Requires: pip install -U ultralytics
"""
import csv, time
from pathlib import Path
import cv2, numpy as np, torch, torchvision
from ultralytics import YOLO

# ---- find an NMS function that exists in this Ultralytics version ----
nms_fn, NMS_SRC = None, None
for mod in ("ultralytics.utils.nms", "ultralytics.utils.ops"):
    try:
        nms_fn = __import__(mod, fromlist=["non_max_suppression"]).non_max_suppression
        NMS_SRC = mod
        break
    except (ImportError, AttributeError):
        pass


def fallback_nms(pred, conf, iou, max_det=300):
    """Plain NMS for a YOLOv8/11/12 output [B, 4+nc, N] (boxes in xywh)."""
    p = pred[0] if isinstance(pred, (list, tuple)) else pred
    out = []
    for x in p:
        x = x.transpose(0, 1)                              # [N, 4+nc]
        boxes, scores = x[:, :4], x[:, 4:]
        s, c = scores.max(1)
        k = s > conf
        boxes, s, c = boxes[k], s[k], c[k]
        xy = torch.cat([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1)
        keep = torchvision.ops.batched_nms(xy, s, c, iou)[:max_det]
        out.append(torch.cat([xy[keep], s[keep, None], c[keep, None].float()], 1))
    return out


if nms_fn is None:
    nms_fn, NMS_SRC = fallback_nms, "own torchvision fallback"
print("NMS used:", NMS_SRC)

KAGGLE_USER = "YOUR_KAGGLE_USERNAME"   # the Kaggle account that owns the datasets
BASE = Path("/kaggle/input/datasets") / KAGGLE_USER
W = BASE / "bdd-eval2"
MODELS = {"YOLOv8n": "8n_best.pt", "YOLOv8s": "8s_best.pt", "YOLOv11n": "11n_best.pt",
          "YOLOv11s": "11s_best.pt", "YOLOv12n": "12n_best.pt", "YOLOv12s": "12s_best.pt"}
GFLOPS = {"YOLOv8n": 8.1, "YOLOv8s": 28.4, "YOLOv11n": 6.4, "YOLOv11s": 21.4,
          "YOLOv12n": 7.3, "YOLOv12s": 23.2}          # fused, from the Ultralytics logs
CONF, IOU, SIZE, WARM, N, BATCH = 0.25, 0.45, 640, 50, 300, 16
dev = "cuda"

imgs = [cv2.imread(str(p)) for p in sorted((BASE / "nuscenes/CAM_FRONT").glob("*.jpg"))[:100]]
print("images preloaded in RAM:", len(imgs), "| GPU:", torch.cuda.get_device_name(0))


def prep(img):
    h, w = img.shape[:2]
    s = min(SIZE / w, SIZE / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    c = np.full((SIZE, SIZE, 3), 114, np.uint8)
    t, l = (SIZE - nh) // 2, (SIZE - nw) // 2
    c[t:t + nh, l:l + nw] = r
    x = torch.from_numpy(np.ascontiguousarray(c[:, :, ::-1].transpose(2, 0, 1)))
    return x.to(dev).float().div_(255).unsqueeze(0)


def post(p):
    return nms_fn(p, CONF, IOU)


sync = torch.cuda.synchronize
rows = []
for name, wf in MODELS.items():
    m = YOLO(str(W / wf)).model.to(dev).eval()
    m.fuse(verbose=False)
    params = sum(p.numel() for p in m.parameters())
    with torch.inference_mode():
        for i in range(WARM):                              # warm-up
            post(m(prep(imgs[i % len(imgs)])))
        pre, fwd, nms = [], [], []
        for i in range(N):                                 # batch 1, timed
            im = imgs[i % len(imgs)]
            sync(); t0 = time.perf_counter()
            x = prep(im); sync(); t1 = time.perf_counter()
            p = m(x); sync(); t2 = time.perf_counter()
            post(p); sync(); t3 = time.perf_counter()
            pre.append(t1 - t0); fwd.append(t2 - t1); nms.append(t3 - t2)
        xb = torch.cat([prep(imgs[i]) for i in range(BATCH)])   # batch 16 throughput
        for _ in range(10):
            post(m(xb))
        sync(); t0 = time.perf_counter()
        for _ in range(30):
            post(m(xb))
        sync(); tb = (time.perf_counter() - t0) / 30
    tot = np.array(pre) + np.array(fwd) + np.array(nms)
    r = {"Model": name, "Params_M": round(params / 1e6, 2), "GFLOPs": GFLOPS[name],
         "pre_ms": round(float(np.mean(pre)) * 1e3, 2), "model_ms": round(float(np.mean(fwd)) * 1e3, 2),
         "nms_ms": round(float(np.mean(nms)) * 1e3, 2), "total_ms_mean": round(float(tot.mean()) * 1e3, 2),
         "total_ms_sd": round(float(tot.std()) * 1e3, 2), "FPS_batch1": round(float(1 / tot.mean()), 1),
         "FPS_batch16": round(BATCH / tb, 1)}
    rows.append(r)
    print(r, flush=True)
    del m; torch.cuda.empty_cache()

with open("/kaggle/working/speed_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("saved /kaggle/working/speed_results.csv | NMS:", NMS_SRC)
