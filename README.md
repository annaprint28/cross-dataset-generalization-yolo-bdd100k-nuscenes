# Cross-dataset generalisation of YOLO detectors: BDD100K → nuScenes

Code, file lists and result tables for the revised manuscript.

BDD100K and nuScenes are not redistributed; obtain them from the official sites.

## Folders

- `splits/`: image-name lists
  - `bdd100k_train.txt`, `bdd100k_val.txt`, `bdd100k_test.txt`: 69,986 / 9,999 / 19,997 images
  - `nuscenes_972_subset.txt`: the 972 nuScenes camera images used for the cross-dataset evaluation
  - `dann_adaptation_heldout{1-4}.txt`, `dann_evaluation_heldout{1-4}.txt`: drive-level splits for the DANN experiment (one nuScenes drive is held out for evaluation; the other three are used for unlabelled adaptation)
- `scripts/`: preprocessing, projection, training, evaluation and analysis scripts
- `results/`: CSV outputs behind the reported tables, and the `args.yaml` files of the training runs
  - `main_models_args/`: arguments of the six main models
  - `ablation_args/`: arguments of the four class-balancing arms

## Models

YOLOv8n/s, YOLOv11n/s and YOLOv12n/s, trained on BDD100K with 8 classes (person, car, bus, truck, motorcycle, bicycle, traffic light, traffic sign): 100 epochs, batch 16, 640 px.

Full settings are in `results/main_models_args/`.

## What each script / file reproduces

| Item | Script → output |
|---|---|
| Training of the six main models | `train_main_yolov{8,11,12}{n,s}.py` (arguments: `results/main_models_args/`) |
| BDD100K label checks and duplicates | `01_check_bdd_labels.py`, `09_label_stats_fast.py`, `09_compare_labels.py`, `10_check_label_duplicates.py` |
| nuScenes 3D-to-2D projection, filtering, class mapping | `03_nuscenes_project.py`, `project_nuscenes_boxes.py`, `verify_nuscenes_boxes.py` |
| The 128 images without a projected object | `08_explain_empty.py` → `results/empty_images_reasons.csv` |
| BDD100K validation evaluation (9,999 images) | `eval_bdd_val_kaggle.py` (`11_eval_bdd_val.py`: local version) → `results/bdd100k_val_results.csv` |
| nuScenes bootstrap (158 keyframe clusters, 1,000 resamples) and paired differences | `ci_bootstrap_nuscenes_ablation.py` → `results/nuscenes_keyframe_summary.csv`, `results/nuscenes_keyframe_paired.csv` |
| Block-clustering sensitivity (16 blocks of 10 consecutive keyframes) | `results/bootstrap_summary_block.csv`, `results/paired_differences_block.csv` |
| Class-balancing ablation: per-class AP and recall (val and test) | `ablation_eval.py` → `results/ablation_results.csv` |
| Class-balancing ablation: bootstrap intervals (300 resamples, val) | `ci_bootstrap_nuscenes_ablation.py` → `results/ablation_val_summary.csv`, `results/ablation_val_paired.csv` |
| DANN with a lambda = 0 control, drive-level split | `make_dann_splits.py`, `dann_train_eval.py` → `results/dann_results.csv` |
| Inference speed (batch 1 and batch 16) | `speed_benchmark.py` → `results/speed_results.csv` |

## Using the scripts

- Windows scripts contain the placeholder `PATH_TO_DATA`; set it to your local dataset folder.
- Kaggle scripts contain `YOUR_KAGGLE_USERNAME`; set `KAGGLE_USER` at the top to the account that owns the datasets.
- Install with `pip install -U ultralytics`; the versions used are listed below.

## Software and hardware

| Stage | Hardware | Ultralytics / PyTorch |
|---|---|---|
| Training of the six main models | RTX 3060 (college lab) | 8.4.62–8.4.82 (stored in the checkpoints) / PyTorch version not recorded |
| Ablation, training | Kaggle GPU | 8.4.175 / 2.11.0+cu128 |
| BDD100K val evaluation; block-clustering analysis | Kaggle Tesla T4 | 8.4.216 / 2.11.0+cu130 |
| nuScenes bootstrap (final), ablation evaluation and intervals, DANN, speed benchmark | Kaggle Tesla T4 | 8.4.218 / 2.11.0+cu130 |

Evaluation settings: 640 px, batch 16, confidence 0.001, NMS IoU 0.6.

nuScenes bootstrap: 1,000 resamples over 158 keyframe clusters (all camera images of one timestamp stay together).

Ablation intervals: 300 resamples over the 9,999 validation images.

Speed: FP32, batch 1, confidence 0.25, IoU 0.45, 50 warm-up and 300 timed images, CUDA synchronisation at each timing boundary.

DANN: YOLOv8n, 1,000 steps (batch 8 source + 8 target images), lambda 0.1 and the control lambda 0.0, seed 42, evaluated on one held-out nuScenes drive. This is an exploratory single-seed experiment.

## Class-balancing ablation

Four arms, YOLOv8n from the COCO-pretrained `yolov8n.pt`, 10 epochs, batch 16, 640 px, AdamW, learning rate 0.001, seed 42:

- No balancing
- Oversampling
- Class-weighted loss
- Both

Rare classes: bus, motorcycle, bicycle.

Class weights (before/after normalising to mean 1):

- Person, car, truck, traffic light, traffic sign: 1 / 0.615
- Bus: 2 / 1.231
- Motorcycle and bicycle: 3 / 1.846

Oversampling: every training image that contains a bus, motorcycle or bicycle is replicated four additional times.

- `class_balance_ablation.py` is an earlier version of the training script (`EPOCHS = 30`). The reported runs used 10 epochs (see `results/ablation_args/`).
- `oversampling.py` is a local utility that writes the duplicates into the training folder in place; do not run it on a folder that is used for other experiments.

## Data notes

- BDD100K test-label origin: see Section [3.2] of the paper.
- BDD100K label files: validation has 10,000 label files for 9,999 images (one label file without an image). 14 / 1 / 3 label files in train / val / test have no matching image.
- nuScenes subset: 972 images with 7,693 projected boxes (person 2,283, car 4,522, bus 165, truck 320, motorcycle 312, bicycle 91).
- 128 images have no projected object (see `results/empty_images_reasons.csv`); they stay in the evaluation as background images.

## Link

Repository: [(https://github.com/annaprint28/cross-dataset-generalization-yolo-bdd100k-nuscenes)]

Dataset licences apply to BDD100K and nuScenes.
