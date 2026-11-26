import sys
import pandas as pd

m = pd.read_csv(sys.argv[1]); e = m[m.n_boxes == 0].copy()

def why(r):
    if r.n_mapped_six_classes == 0: return "A: no six-class object in this keyframe"
    if r.n_in_front_of_camera == 0: return "B: six-class objects exist, all behind this camera"
    return "C: objects in front of camera, but outside the image or too small"

e["reason"] = e.apply(why, axis=1)
print(f"{len(e)} empty images out of {len(m)}\n")
print(e["reason"].value_counts().to_string()); print()
print(pd.crosstab(e["cam"], e["reason"]).to_string())
e.to_csv("empty_images_reasons.csv", index=False)
print("\nSaved empty_images_reasons.csv")