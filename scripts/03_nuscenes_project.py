"""Project nuScenes 3D boxes to 2D YOLO labels with explicit filters.
min_vis tokens: 1=0-40%, 2=40-60%, 3=60-80%, 4=80-100% visible (0 = no filter).
Several filter settings can be run in ONE process (tables are loaded only once) with --also NAME:MIN_VIS:MAX_DIST:MIN_H"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points, BoxVisibility
from nuscenes.utils.splits import create_splits_scenes

CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]

def map_cls(n):
    if n.startswith("human.pedestrian."): return "person"
    if n == "vehicle.car": return "car"
    if n.startswith("vehicle.bus."): return "bus"
    if n == "vehicle.truck": return "truck"
    if n == "vehicle.motorcycle": return "motorcycle"
    if n == "vehicle.bicycle": return "bicycle"
    return None

ap = argparse.ArgumentParser()
ap.add_argument("--dataroot", required=True); ap.add_argument("--version", default="v1.0-trainval")
ap.add_argument("--out", required=True)
ap.add_argument("--names", default="person,car,bus,truck,motorcycle,bicycle,traffic light,traffic sign")
ap.add_argument("--subset_list")
ap.add_argument("--image_dir")
ap.add_argument("--min_vis", type=int, default=0); ap.add_argument("--max_dist", type=float, default=1e9)
ap.add_argument("--min_h", type=float, default=0)
ap.add_argument("--min_side640", type=float, default=2.0)
ap.add_argument("--min_clip_ratio", type=float, default=0.0)
ap.add_argument("--also", nargs="*", default=[], help="extra runs: NAME:MIN_VIS:MAX_DIST:MIN_H  e.g. nusc_strict:3:50:20")
a = ap.parse_args()

ids = {n: i for i, n in enumerate(a.names.split(","))}
print("Loading nuScenes tables (30-90 s, a few minutes on a slow laptop)...", flush=True)
nusc = NuScenes(version=a.version, dataroot=a.dataroot, verbose=False)
print("Loaded.", flush=True)
val_scenes = set(create_splits_scenes()["val"])
subset = set(Path(l.strip()).stem for l in open(a.subset_list)) if a.subset_list else None

def run(outdir, min_vis, max_dist, min_h):
    out = Path(outdir); (out/"labels").mkdir(parents=True, exist_ok=True)
    counts = {k: 0 for k in ids if k in ["person","car","bus","truck","motorcycle","bicycle"]}
    rows, dropped = [], {"behind_camera": 0, "vis": 0, "dist": 0, "small": 0, "clip": 0}
    for sc in nusc.scene:
        if sc["name"] not in val_scenes: continue
        tok = sc["first_sample_token"]
        while tok:
            s = nusc.get("sample", tok)
            for cam in CAMS:
                sd = nusc.get("sample_data", s["data"][cam])
                stem = Path(sd["filename"]).stem
                if subset is not None and stem not in subset: continue
                img_path = str(Path(a.dataroot)/sd["filename"])
                if a.image_dir:
                    found = [c for e in (".jpg", ".jpeg", ".png") for c in (Path(a.image_dir)/cam/(stem+e), Path(a.image_dir)/(stem+e)) if c.exists()]
                    if not found: continue
                    img_path = str(found[0])
                path, boxes, K = nusc.get_sample_data(sd["token"], box_vis_level=BoxVisibility.NONE)
                W, H = sd["width"], sd["height"]; lines = []; n_all = len(boxes); n_map = 0; n_front = 0
                for b in boxes:
                    ann = nusc.get("sample_annotation", b.token); c = map_cls(ann["category_name"])
                    if c is None: continue
                    n_map += 1
                    if int(ann["visibility_token"] or 0) < min_vis: dropped["vis"] += 1; continue
                    if np.linalg.norm(b.center) > max_dist: dropped["dist"] += 1; continue
                    cor = b.corners(); cor = cor[:, cor[2] > 0.1]
                    if cor.shape[1] == 0: dropped["behind_camera"] += 1; continue
                    n_front += 1
                    pts = view_points(cor, np.array(K), normalize=True)[:2]
                    x1, y1, x2, y2 = pts[0].min(), pts[1].min(), pts[0].max(), pts[1].max()
                    full = (x2-x1)*(y2-y1)
                    cx1, cy1, cx2, cy2 = max(x1,0), max(y1,0), min(x2,W), min(y2,H)
                    if cx2 <= cx1 or cy2 <= cy1: dropped["clip"] += 1; continue
                    if (cx2-cx1)*(cy2-cy1)/max(full,1e-6) < a.min_clip_ratio: dropped["clip"] += 1; continue
                    if (cy2-cy1) < min_h: dropped["small"] += 1; continue
                    if (cx2-cx1)*640/W <= a.min_side640 or (cy2-cy1)*640/H <= a.min_side640: dropped["small"] += 1; continue
                    lines.append(f"{ids[c]} {(cx1+cx2)/2/W:.6f} {(cy1+cy2)/2/H:.6f} {(cx2-cx1)/W:.6f} {(cy2-cy1)/H:.6f}")
                    counts[c] += 1
                (out/"labels"/f"{stem}.txt").write_text("\n".join(lines))
                rows.append([img_path, sc["name"], cam, len(lines), n_all, n_map, n_front])
            tok = s["next"]
        print(f"  [{outdir}] scene {sc['name']} done, images so far: {len(rows)}", flush=True)
    with open(out/"manifest.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "scene", "cam", "n_boxes", "n_annotations_all_classes", "n_mapped_six_classes", "n_in_front_of_camera"]); w.writerows(rows)
    stats = {"images": len(rows), "images_with_boxes": sum(r[3] > 0 for r in rows),
             "images_without_boxes": sum(r[3] == 0 for r in rows), "per_class_boxes": counts,
             "total_boxes": sum(counts.values()), "dropped": dropped,
             "run": {"out": outdir, "min_vis": min_vis, "max_dist": max_dist, "min_h": min_h}, "args": vars(a)}
    json.dump(stats, open(out/"stats.json", "w"), indent=2)
    print(f"\n=== {outdir}: images={stats['images']} with_boxes={stats['images_with_boxes']} "
          f"without={stats['images_without_boxes']} total_boxes={stats['total_boxes']}\n    per_class={counts}\n", flush=True)

runs = [(a.out, a.min_vis, a.max_dist, a.min_h)]
for spec in a.also:
    n, mv, md, mh = spec.split(":"); runs.append((n, int(mv), float(md), float(mh)))
for r in runs:
    print("Running", r, flush=True); run(*r)
print("ALL DONE")
