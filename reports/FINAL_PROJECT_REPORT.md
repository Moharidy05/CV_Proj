# Computer Vision Fall '26 — Final Project Report
## Fine-Grained Animal Recognition (Classification, Multi-Class Segmentation, Object Detection & Few-Shot Learning)

---

## 1. Executive Summary & Team Attribution

This project implements a 3-stage Computer Vision pipeline for fine-grained recognition across **17,264 images** covering **225 animal subcategories** (`195` bird species, `9` cat breeds, and `21` dog breeds). Given an unconstrained RGB image, the pipeline:
1. Classifies the parent class (`bird`, `cat`, or `dog`) in **Stage 1 (Part A)**.
2. Runs 4-class semantic segmentation (`background`, `bird`, `cat`, `dog`) in **Stage 2a (Part B)** for all animals (keeping original RGB foreground pixels on a pure black background) and runs bird bounding-box detection in **Stage 2b (Part C)** for birds.
3. Recognizes the exact fine-grained species or breed in **Stage 3** using both **cropped detected bird** and **segmented black-background bird** few-shot models (**Parts D-a & D-b**, with calibrated `"no match"` rejection on unseen species) and **segmented (Part B predicted masks) vs. raw** cat/dog breed classifiers (**Part E**).

### 1.1 Three-Stage Pipeline Architecture

```text
                        +-----------------------------+
                        |       Input RGB Image       |
                        +--------------+--------------+
                                       |
                                       v
                +---------------------------------------------+
                |  Stage 1 — Part A: Parent Classification    |
                |  EfficientNet-B0  (Abdelrahman Yasser)      |
                |  Outputs: "bird" | "cat" | "dog" (99.83%)   |
                +----------------------+----------------------+
                                       |
             +-------------------------+-------------------------+
             | (All Animals)                                     | (If "bird")
             v                                                   v
+----------------------------------------+         +----------------------------------------+
| Stage 2a — Part B: 4-Class Segmentation|         | Stage 2b — Part C: Bird Detection      |
| ResNet34-UNet  (Yousef, 92.24% mIoU)   |         | Faster R-CNN MobileNetV3-FPN (Saif)    |
| -> Save <stem>_segmentation_mask.png   |         | -> Save <stem>_detection.png           |
| -> Extract black-BG RGB foreground     |         | -> Crop bird (+5% pad, 99.88% mAP@0.5)  |
+-------------------+--------------------+         +-------------------+--------------------+
                    |                                                  |
        +-----------+-----------+                                      |
        | (cat / dog)           | (bird)                               v
        v                       v                         +---------------------------------+
+-----------------------+  +--------------------------+   | Stage 3a — Part D-a Few-Shot    |
| Stage 3c — Part E     |  | Stage 3b — Part D-b      |   | From-Scratch ResNet-18 (Saif)   |
| Pet Breed Classifier  |  | Segmented Bird Few-Shot  |   | 90.58% 5-shot / thr=0.355       |
| ResNet-18 (Badr)      |  | ResNet-18 (93.43% 5-shot)|   +----------------+----------------+
| 89.43% seg / 88.57% r |  | (Ahmed)                  |                    |
+-----------+-----------+  +------------+-------------+                    |
            |                           +-----------------+----------------+
            v                                             v
+-----------------------+                  +---------------------------------+
| Write <stem>.txt      |                  | Write <stem>.txt                |
| Line 1: cat or dog    |                  | Line 1: bird                    |
| Line 2: pet breed     |                  | Line 2: bird species            |
+-----------------------+                  +---------------------------------+
```

### 1.2 Team Attribution & Artifact Map

| Team Member | Stage / Component | Source Code | Active Checkpoint (`checkpoints/`) | Output Folder (`outputs/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Mohamed Hany** | Stage 0 Data Backbone & Splits, Part E Inference Helper, Unified CLI & Exam Scripts | `src/data/`, `splits/`, `src/part_e_pet_recognition/inference.py`, `main.py`, `scripts/`, `run_pipeline.bat`, `test/test.py` | Orchestrates all 7 checkpoints | `outputs/integrated_pipeline/`, `outputs/individual_test/` |
| **Abdelrahman Yasser** | **Part A** — Stage 1 Parent Classification (`bird`, `cat`, `dog`) | `src/part_a_classification/{model,train,inference}.py` | `part_a_abdelrahman_yasser_efficientnet_b0_best.pth` | `outputs/part_a_abdelrahman_yasser/` |
| **Yousef** | **Part B** — Stage 2 Multi-Class Semantic Segmentation (`0..3`) | `src/part_b_segmentation/{model,metrics,train,inference}.py` | `part_b_yousef_resnet34_unet_best.pth` | `outputs/part_b_yousef/` |
| **Saif Hendy** (`saif-hendy`) | **Part C** — Stage 2 Bird Object Detection (`da_safe`) & **Part D-a** — Stage 3 Cropped Bird Few-Shot (From-Scratch) | `src/part_c_detection/`, `splits/part_d_a_safe_detector/`, `src/part_d_bird_fewshot/part_d_a/` | `part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth`, `part_d_a_saif_hendy_resnet18_scratch_cropped_best.pth` | `outputs/part_c_saif_hendy/`, `outputs/part_d_a_saif_hendy/` |
| **Ahmed** (`ahmed`) | **Part D-b** — Stage 3 Segmented Bird Few-Shot (Black-BG) | `src/part_d_bird_fewshot/part_d_b/{model,metrics,train,inference}.py` | `part_d_b_ahmed_resnet18_segmented_best.pth` | `outputs/part_d_b_ahmed/` |
| **Badr Sabry** | **Part E** — Stage 3 Cat & Dog Breed Recognition (Raw & Predicted-Mask Segmented) | `src/part_e_pet_recognition/{train_raw,train_segmented}.py`, `scripts/test_{pet_models,segmentation}.py` | `part_e_badr_sabry_resnet18_pet_segmented_best.pth`, `part_e_badr_sabry_resnet18_pet_raw_best.pth` | `outputs/part_e_badr_sabry/` |

---

## 2. Data Preparation & Fixed Split Strategy

All splits are generated once deterministically (`seed=42`, `val_ratio=0.2`) by `src/data/create_splits.py` and frozen in `splits/split_summary.json` and `splits/*.csv`.

### 2.1 Dataset Structure & Composition (`17,264` Total Images, `225` Subclasses)

| Parent Class | Total Images | Share | Subclasses | Master Train (80.00%) | Master Val (20.00%) | Raw Annotations Available |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Bird** | 11,431 | 66.21% | 195 species | 9,142 | 2,289 | `images/`, `masks/`, bounding boxes |
| **Dog** | 4,119 | 23.86% | 21 breeds | 3,300 | 819 | `images/`, `masks/` (trimaps) |
| **Cat** | 1,714 | 9.93% | 9 breeds | 1,369 | 345 | `images/`, `masks/` (trimaps) |
| **Total** | **17,264** | **100.00%** | **225** | **13,811** | **3,453** | |

### 2.2 Per-Task Leakage-Free Splits (`splits/split_summary.json`)

| Task | Manifest Files | Train Split | Validation / Test Split | Split Guarantee |
| :--- | :--- | :--- | :--- | :--- |
| **Part A** (Classification) | `splits/part_a_classification_{train,val}.csv` | 13,811 (**80.00%**) | 3,453 (**20.00%**) | Stratified on `parent__subclass` |
| **Part B** (Segmentation) | `splits/part_b_segmentation_{train,val}.csv` | 13,811 (**80.00%**) | 3,453 (**20.00%**) | Identical master split (100% masks) |
| **Part C** (Bird Detection) | `splits/part_c_detection_*.csv` + `splits/part_d_a_safe_detector/` | Master: 9,142 (`79.98%`); `da_safe` train: **7,308** (156 sp.) | Master: 2,289 (`20.02%`); `da_safe`: **597** sel / **613** cal / **620** test | Zero overlap with Part D's 39 unseen val species |
| **Part D** (Bird Few-Shot) | `splits/part_d_bird_fewshot_{train,val}.csv` | 9,138 (**79.94%**, **156 species**) | 2,293 (**20.06%**, **39 unseen species**) | **Class-disjoint** (`0` species overlap) |
| **Part E** (Pet Recognition) | `splits/part_e_pet_recognition_{train,val}.csv` | 4,669 (**80.04%**, 30 breeds) | 1,164 (**19.96%**, 30 breeds) | Master-split subset (`9` cat + `21` dog breeds) |

### 2.3 Shared Preprocessing Pipeline (`src/data/preprocessing.py` & `src/data/datasets.py`)
- **RGB loading (`load_rgb`):** Loads every image in 3-channel RGB (`Image.open(...).convert("RGB")`).
- **Aspect-ratio square padding & resizing (`pad_to_square`, `cls_transforms`, `fewshot_transforms`):** Pads non-square images with black borders before resizing to `224 x 224` (Parts A, D, E) to avoid distorting fine-grained features (beaks, ears, posture).
- **Normalization & training augmentations:** ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)` across all models. Classification/few-shot training uses `RandomHorizontalFlip(0.5)`, `RandomRotation(15)`, and `ColorJitter(0.2, 0.2, 0.2)`; segmentation training resizes images (bilinear) and masks (nearest) to `256 x 256` with `RandomHorizontalFlip(0.5)`.
- **Trimap & binary mask unification (`mask_to_multiclass`):** Maps Oxford-IIIT Pet trimaps (`{1: fg, 2: bg, 3: border}` -> `fg = 1 | 3`) and binary bird masks (`> 0`) into unified 4-class IDs `{0: background, 1: bird, 2: cat, 3: dog}`.
- **Predicted-mask & black-background foreground extraction (`apply_seg_mask`, `FineGrainedDataset(pred_mask_dir=...)`):** Retains real RGB pixels where `pred_mask == target_class_id` and sets all other pixels to `(0, 0, 0)`. Supports loading cached **Part B predicted 4-class masks** directly during segmented training and evaluation.
- **Bounding-box parsing & cropping (`crop_bird`):** Parses `bbox_xyxy` (`[x1, y1, x2, y2]`) and crops with `+5%` padding clipped to image bounds for Part D-a.

---

## 3. Models & Techniques Used (Parts A–E)

| # | Task / Model | Architecture | Loss & Optimization | Key Design Choice |
| :-: | :--- | :--- | :--- | :--- |
| **a** | **Part A** (`EfficientNet-B0`) | Pretrained EfficientNet-B0 (`1280 -> 3`, 4.01M params) | Inverse-frequency class-weighted `CrossEntropyLoss(label_smoothing=0.05)`, AdamW (`1e-4` / `1e-3`), CosineAnnealingLR, 8 ep, AMP | Inverse-frequency weighting offsets the 66% / 24% / 10% parent class imbalance |
| **b** | **Part B** (`ResNet34-UNet`) | Pretrained ResNet-34 encoder + 4-stage transposed-conv U-Net decoder (`256x256 -> 4 ch`) | `0.5 * CrossEntropyLoss + 0.5 * MultiClassDiceLoss`, AdamW (`1e-4` / `1e-3`), CosineAnnealingLR, 15 ep, AMP | Direct `256x256` segmentation with nearest-neighbor upscaling back to original `(H, W)` |
| **c** | **Part C** (`Faster R-CNN`) | Pretrained MobileNetV3-Large FPN (`COCO_V1`, 2 classes, 18.93M params) | Multi-task RPN + ROI box/cls losses, SGD (`lr=0.01`, momentum `0.9`), 300-iter warmup + cosine, 10 ep (`da_safe`), AMP | Excludes all 39 Part D validation species from detector training; frozen crop threshold `0.0` |
| **d** | **Part D-a** (Cropped Few-Shot — Saif Hendy) | **From-scratch** ResNet-18 (`weights=None`, 11.18M params) -> 512-d L2 emb on Part C detected crops | S1 CosineClassifier (`s=16`, 100 ep, SGD `lr=0.1`) on 130 `train_base` sp. + S2 5-way 5-shot Proto (20 ep, SGD `lr=0.005`, best ep 16) | Zero pretrained weights (`da_fewshot_v1`); `no_match_thr=0.355` frozen on 26 `val_internal` sp. |
| **e** | **Part D-b** (Segmented Few-Shot — Ahmed) | Pretrained ResNet-18 + BNNeck -> 512-d L2 emb (`mode="segmented"`) | S1 FP32-safe ArcFace (`s=24, m=0.25`, 12 ep) + S2 5-way 5-shot episodic Prototypical fine-tuning (5 ep), AdamW, AMP | Trained on pure black-background segmented birds; calibrated open-set `no_match_thr=0.370` |
| **f** | **Part E Raw** (Pet Baseline) | Pretrained ResNet-18 (`512 -> 30`) | `CrossEntropyLoss`, Adam (`lr=1e-4`), 5 ep, `batch_size=16`, `seed=42` | Unsegmented original cat/dog baseline across 30 breeds |
| **g** | **Part E Segmented** (Pet Primary) | Pretrained ResNet-18 (`512 -> 30`) | `CrossEntropyLoss`, Adam (`lr=1e-4`), 5 ep, `batch_size=16`, `seed=42` | Trained directly on **Part B's predicted 4-class masks** (black background) to match Stage 2 pipeline output |

---

## 4. Training & Testing Times + Saved Training Logs

All execution times and metrics below are directly measured on **NVIDIA GeForce RTX 3050** (CUDA) and recorded in `outputs/` (`eval_timing.json`, `training_history.csv`, `train_log.txt`, `submitted_10ep_run/`, and `eval_summary_*.json`).

### 4.1 Master Training, Inference Time & Metrics Summary

| Task / Part | Model | Input Type | Split (Train / Val) | Training Time | Testing / Inference Time | Final Train Metric | Final Val Metric |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Part A** (Parent Cls) | EfficientNet-B0 | `224x224` padded RGB | `13,811 / 3,453` (`80.0% / 20.0%`) | `1,909.20 s` (`31.82 min`, 8 ep) | `137.96 s` / `3,453` (`39.95 ms/img`; `3.05 ms` GPU fwd) | `99.94%` acc, `99.88%` F1 (`loss 0.2829`) | `99.83%` acc, `99.61%` F1 (`3,447 / 3,453`) |
| **Part B** (4-Cls Seg) | ResNet34-UNet | `256x256` RGB + 4-cls mask | `13,811 / 3,453` (`80.0% / 20.0%`) | `7,273.66 s` (`121.23 min`, 15 ep) | `138.85 s` / `3,453` (`40.21 ms/img`; `6.33 ms` GPU fwd) | `98.34%` pix acc, `94.37%` mIoU (`loss 0.0640`) | `97.80%` pix acc, `92.24%` mIoU, `95.94%` mDice |
| **Part C** (Bird Det) | Faster R-CNN MobileNetV3 | RGB + XYXY boxes (`da_safe`) | `7,308` tr / `597` sel / `620` test | `70.2 min` (`~4,212 s`, 10 ep submitted; 6-ep ref `39.3 m`) | `10.7 s` / `620` test (`11.85 ms/img`) | `train_sample` (600): `99.00%` mAP@0.5, `91.75%` mAP@0.5:0.95 | Test: `99.88%` mAP@0.5, `84.93%` mAP@0.5:0.95, `91.11%` IoU |
| **Part D-a** (Bird Few-Shot) | ResNet-18 (from scratch) | Part C detected crop (`224x224`) | `7,613` base (`130` sp.) / `1,525` int (`26`) / `2,293` off (`39`) | `158.2 min` (`111.03m` S1 + `45.86m` S2) | `7.5 s` / `2,293` crops (`3.26 ms/img`; `2.96 ms` med fwd) | S1 best: `98.19%` acc; S2 best ep 16: `99.94%` ep acc (`loss 0.0029`) | Official (39 sp.): `78.48%` 1-shot, `90.58%` 5-shot, `62.42%` OS-F1 |
| **Part D-b** (Bird Few-Shot) | ResNet-18 + BNNeck | Segmented black-BG (`224x224`) | `9,138 / 2,293` (`79.9% / 20.1%`; `156 / 39` sp.) | `2,095.72 s` (`34.93 min`, 12+5 ep) | `19.01 s` / `2,293` imgs (`8.29 ms/img`) | S1 ep 12: `92.27%` acc; S2 ep 5: `98.13%` acc (`loss 0.0632`) | Unseen (39 sp.): `84.26%` 1-shot, `93.43%` 5-shot, `69.53%` OS-F1 |
| **Part E (Raw)** (Pet Cls) | ResNet-18 | Original RGB (`224x224`) | `4,669 / 1,164` (`80.0% / 20.0%`, 30 breeds) | `489.67 s` (`8.16 min`, 5 ep) | `11.16 s` / `1,164` (`9.58 ms/img`; `2.58 ms` GPU fwd) | `96.08%` acc (`loss 0.1502`; best ep 4: `95.59%`) | `88.57%` acc (`1,031 / 1,164`; cat `87.83%`, dog `88.89%`) |
| **Part E (Seg)** (Pet Cls) | ResNet-18 | Part B pred-mask black-BG (`224x224`) | `4,669 / 1,164` (`80.0% / 20.0%`, 30 breeds) | `541.72 s` (`9.03 min`, 5 ep; +`91.07 s` mask cache) | `17.39 s` / `1,164` (`14.94 ms/img`; `4.52 ms` GPU fwd) | `95.10%` acc (`loss 0.1764`; best ep 4: `93.96%`) | `89.43%` acc (`1,041 / 1,164`; cat `89.57%`, dog `89.38%`) |

### 4.2 Saved Training & Timing Log Excerpts

```text
[Part A — outputs/part_a_abdelrahman_yasser/{training_history.csv, eval_timing.json}]
ep 1: train_loss=0.3786 train_acc=96.81% val_loss=0.2992 val_acc=99.54% val_f1=99.16% (436.49s)
ep 8: train_loss=0.2829 train_acc=99.94% val_loss=0.2834 val_acc=99.83% val_f1=99.61% (202.14s) | train=1909.20s
eval (n=3453, bs=32): 137.96s total (39.95 ms/img) | 10.54s GPU forward (3.05 ms/img) | val_acc=99.83%

[Part B — outputs/part_b_yousef/{training_history.csv, eval_timing.json}]
ep 01: train_loss=0.2327 val_loss=0.1562 train_miou=0.7559 val_miou=0.8398 val_acc=0.9571 (639.14s)
ep 15: train_loss=0.0640 val_loss=0.0820 train_miou=0.9437 val_miou=0.9224 val_mdice=0.9594 val_acc=0.9780 (383.96s) | sum=7273.66s
eval (n=3453, bs=16): 138.85s total (40.21 ms/img) | 21.85s GPU forward (6.33 ms/img) | mIoU=92.24%

[Part C — outputs/part_c_saif_hendy/submitted_10ep_run/train_log.txt]
Submitted 10-ep da_safe run (20261210-033950_da-safe-e10): 70.2 min | test (n=620): 10.7s (11.85 ms/img)
Official test: mAP50=0.9988, mAP75=0.9485, mAP50-95=0.8493, top1 IoU=0.9111 | train_sample(600): mAP50=0.9900

[Part D-a — outputs/part_d_a_saif_hendy/{train_log.txt, trainingTerminalLog.png}]
S1 epoch 001/100 | loss 5.0679 acc 0.0205 | val_internal 5w1s 0.3284 5w5s 0.4021 | 56s+5s | best
S2 epoch 016/20  | proto loss 0.0029 ep acc 0.9994 | val_internal 5w1s 0.7974 5w5s 0.9147 | 96s+4s | best
=== 20261213-231635_scratch-r18 finished in 158.2 min | val_official embed (n=2293): 7.5s (3.26 ms/img) ===

[Part D-b — outputs/part_d_b_ahmed/{training_history.csv, eval_summary.json}]
stage1_arcface ep 12: loss=2.1849 acc=92.27% | 1shot=0.8190 5shot=0.9315 (123.79s)
stage2_proto   ep 05: loss=0.0632 acc=98.13% | 1shot=0.8426 5shot=0.9343 os_f1=0.6953 (96.80s) | train=2095.72s | eval=19.01s

[Part E (Raw & Segmented on Part B Predicted Masks) — outputs/part_e_badr_sabry/train_log.txt]
raw ep 1/5: train loss 1.1800 acc 71.58% | val loss 0.4809 acc 86.17% | 184.9s
raw ep 4/5: train loss 0.1773 acc 95.59% | val loss 0.3784 acc 88.57% | 77.4s (best)
raw ep 5/5: train loss 0.1502 acc 96.08% | val loss 0.4344 acc 86.77% | 75.7s | train=489.67s | eval=11.16s (9.58 ms/img)
seg (pred masks) cache: 5833 masks in 91.07s (15.61 ms/img)
seg ep 1/5: train loss 1.1811 acc 70.74% | val loss 0.5445 acc 83.25% | 147.0s
seg ep 4/5: train loss 0.2196 acc 93.96% | val loss 0.3701 acc 89.43% | 97.9s (best)
seg ep 5/5: train loss 0.1764 acc 95.10% | val loss 0.5198 acc 84.45% | 100.5s | train=541.72s | eval=17.39s (14.94 ms/img)
```

---

## 5. Part A — Parent Classification Results

- **Split Percentage:** **80.00%** Train (`13,811` images) / **20.00%** Validation (`3,453` images), `seed=42`.
- **Best Checkpoint:** Epoch 8 / 8 (`checkpoints/part_a_abdelrahman_yasser_efficientnet_b0_best.pth`).
- **Training vs. Validation (Ep 8):** Train accuracy **99.94%** (`loss 0.2829`), Validation accuracy **99.83%** (`loss 0.2834`, Macro F1 **99.61%**).
- **Validation Timing (`eval_timing.json`):** `137.96 s` total (`39.95 ms/img`), `10.54 s` GPU forward (`3.05 ms/img`) on `3,453` images.

| Class | Validation Samples | Correct | Per-Class Accuracy (Recall) |
| :--- | ---: | ---: | ---: |
| **Bird** | 2,289 | 2,287 | **99.91%** |
| **Cat** | 345 | 342 | **99.13%** |
| **Dog** | 819 | 818 | **99.88%** |
| **Overall (Macro F1: 99.61%)** | **3,453** | **3,447** | **99.83%** |

![Part A Parent Classification Validation Predictions](figures/part_a_classification_samples.png)

![Part A Validation Confusion Matrix](figures/part_a_confusion_matrix.png)

![Part A Training & Validation Curves](figures/part_a_training_curves.png)

---

## 6. Part B — 4-Class Semantic Segmentation Results

- **Split Percentage:** **80.00%** Train (`13,811` images) / **20.00%** Validation (`3,453` images), `seed=42`.
- **Best Checkpoint:** Epoch 15 / 15 (`checkpoints/part_b_yousef_resnet34_unet_best.pth`).
- **Validation Timing (`eval_timing.json`):** `138.85 s` total (`40.21 ms/img`), `21.85 s` GPU forward (`6.33 ms/img`) on `3,453` images.

| Split | Loss | Pixel Accuracy | Mean IoU (`mIoU`) | Mean Dice (`mDice`) | Background IoU | Bird IoU | Cat IoU | Dog IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train (Ep 15)** | 0.0640 | 98.34% | 94.37% | — | — | — | — | — |
| **Validation (Ep 15)** | **0.0820** | **97.80%** | **92.24%** | **95.94%** | **97.25%** | **89.98%** | **90.45%** | **91.27%** |

![Part B Multi-Class Semantic Segmentation Samples](figures/part_b_segmentation_samples.png)

![Part B Segmentation Training Curves](figures/part_b_training_curves.png)

---

## 7. Part C — Bird Object Detection Results

- **Protocol:** `da_safe` leakage-free split (`7,308` train / `597` selection / `613` calibration / `620` official test; `0` overlap with Part D's 39 unseen species).
- **Checkpoint:** `checkpoints/part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth` (submitted run `20261210-033950_da-safe-e10`, Epoch 10 / 10, frozen `crop_score_thr = 0.0`, `0%` no-detection rate).
- **Artifacts:** `outputs/part_c_saif_hendy/submitted_10ep_run/` (submitted 10-ep run logs/metrics/curves) and `outputs/part_c_saif_hendy/` (6-ep local reference run).

| Evaluation Subset | Images | mAP@0.5 | mAP@0.75 | mAP@0.5:0.95 | Precision | Recall | F1 | Top-Box Mean IoU | Top-Box IoU ≥ 0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Official `test` (submitted, 10 ep)** | 620 | **99.88%** | **94.85%** | **84.93%** | **99.20%** | **99.68%** | **99.44%** | **91.11%** | **99.35%** |
| `calibration` (10 ep) | 613 | 99.01% | 95.44% | 84.83% | 99.35% | 99.67% | 99.51% | 91.40% | 99.51% |
| `selection` (Ep 10 best) | 597 | 98.98% | 94.30% | 85.51% | 99.00% | 99.50% | 99.25% | 91.68% | 99.33% |
| `train_sample` (600 train imgs, 10 ep) | 600 | 99.00% | 98.99% | 91.75% | 99.83% | 99.83% | 99.83% | 94.54% | 99.83% |
| *Separate 6-ep run (`test`, ref only)* | *620* | *98.92%* | *94.30%* | *83.58%* | *98.56%* | *99.19%* | *98.87%* | *90.63%* | *99.03%* |

![Part C Bird Detection Official Test Predictions (10-Epoch Submitted Model)](figures/part_c_detection_samples_10ep.png)

![Part C Detection Training Curves (10-Epoch Submitted Model)](figures/part_c_training_curves_10ep.png)

---

## 8. Parts D & E — Fine-Grained Recognition Results

### 8.1 Part D — Bird Few-Shot Recognition: Cropped vs. Segmented (39 Disjoint Unseen Species)

| Experiment | Author | Input Mode | Backbone | 5-Way 1-Shot | 5-Way 5-Shot | Closed-Set Top-1 | Open-Set Acc | Open-Set F1 (P / R) | `"no match"` Thr |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Part D-a** (`val_official`) | **Saif Hendy** | Part C detected crop | **From-scratch** ResNet-18 (`weights=None`) | **78.48% ± 0.62%** | **90.58% ± 0.35%** | **76.70%** | **67.95%** | **62.42%** (`63.6% / 61.3%`) | `0.355` (frozen on `val_internal`) |
| *Part D-a (`val_internal`, 26 sp.)* | *Saif Hendy* | *Part C detected crop* | *From-scratch ResNet-18* | *79.67% ± 0.62%* | *91.51% ± 0.35%* | *78.30%* | *70.85%* | *64.66%* (`69.7% / 60.3%`) | *`0.355`* |
| **Part D-b** (`val_official`) | **Ahmed** | Segmented black-BG (`mode="segmented"`) | Pretrained ResNet-18 + BNNeck | **84.26% ± 0.76%** | **93.43% ± 0.39%** | **84.30%** | **73.50%** | **69.53%** (`70.3% / 68.8%`) | `0.370` |

**Comparison:** Part D-a achieves **90.58% 5-way 5-shot** on 39 unseen bird species strictly from scratch (0 pretrained weights), while Part D-b (Ahmed) achieves **93.43% 5-way 5-shot** and **69.53% open-set F1** on black-background segmented birds. Combining both branches in `--mode both` strengthens open-set separation on raw unseen photos.

![Part D Bird Few-Shot Cropped vs. Segmented & Unseen Anchor Comparison](figures/part_d_fewshot_comparison.png)

![Part D-a Stage 1 From-Scratch Representation Learning Curves](figures/part_d_a_curves_stage1.png)

![Part D-a Stage 2 Episodic Prototypical Fine-Tuning Curves](figures/part_d_a_curves_stage2.png)

![Part D-b Segmented Bird Few-Shot Training Curves](figures/part_d_b_training_curves.png)

### 8.2 Live Unseen Anchor Few-Shot Evaluation (`outputs/individual_test/result.json`)
Saved run on unseen validation species from `splits/part_d_bird_fewshot_val.csv` in `--mode both` (ensemble threshold `0.3625`, runtime `7,539.79 ms` across anchor + 15 candidate images):
- **Anchor:** `Blue_Headed_Vireo_0116_156049.jpg` (`gt: Blue_headed_Vireo`) vs. 5 unseen candidate species (3 images each):
  - `#1 Blue_headed_Vireo`: **`0.7318`** (`crop=0.8430`, `seg=0.6206`) — **MATCH**
  - `#2 Warbling_Vireo`: `0.3847` | `#3 Pine_Grosbeak`: `0.0616` | `#4 Scissor_tailed_Flycatcher`: `-0.0001` | `#5 Brandt_Cormorant`: `-0.0455`
- **No-Match Thresholding:** Any unseen anchor whose highest candidate similarity falls below the calibrated threshold (`0.355` cropped / `0.370` segmented / `0.3625` ensemble) outputs `no match` to `outputs/individual_test/result.txt`.

### 8.3 Part E — Cat & Dog Breed Recognition: Raw vs. Predicted-Mask Segmented (30 Breeds, `1,164` Val Images)

| Experiment | Input Mode | Train Time | Final Train Acc | Overall Val Accuracy | Cat Accuracy (`345` imgs) | Dog Accuracy (`819` imgs) | Val Infer Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Part E Raw** (Baseline) | Original RGB (`mode="raw"`) | `489.67 s` (`8.16 m`) | `96.08%` (`ep 4: 95.59%`) | **88.57%** (`1,031 / 1,164`) | **87.83%** (`303 / 345`) | **88.89%** (`728 / 819`) | `11.16 s` (`9.58 ms/img`) |
| **Part E Segmented** (Primary) | Part B predicted-mask black-BG | `541.72 s` (`9.03 m`) | `95.10%` (`ep 4: 93.96%`) | **89.43%** (`1,041 / 1,164`) | **89.57%** (`309 / 345`) | **89.38%** (`732 / 819`) | `17.39 s` (`14.94 ms/img`) |

**Comparison:** Training Part E-segmented directly on **Part B's predicted 4-class masks** (black background) improves validation accuracy over the raw unsegmented baseline by **`+0.86%`** overall (`+1.74%` on cats, `+0.49%` on dogs) while aligning training and inference mask distributions.

![Part E Cat & Dog Recognition: Raw vs. Segmented Visual Comparison](figures/part_e_pet_comparison.png)

![Part E Validation Accuracy Bar Chart: Raw vs. Segmented](figures/part_e_accuracy_chart.png)

### 8.5 Predicted-Mask Transfer & Domain-Gap Analysis (Part B -> Parts D-b & E)

To satisfy the multi-stage pipeline requirement that Stage 3 segmented models operate cleanly on Stage 2's predicted masks rather than ground-truth masks alone:
- **Part E (Segmented):** Added optional `pred_mask_dir` support to `FineGrainedDataset` (`src/data/datasets.py`), cached all `5,833` Part B predicted masks in `91.07 s` (`15.61 ms/img`), and retrained Part E-segmented directly on Part B's predicted masks, achieving **89.43%** val accuracy (`+0.86%` above Raw).
- **Part D-b (Ahmed):** Preserved Ahmed's submitted checkpoint (`checkpoints/part_d_b_ahmed_resnet18_segmented_best.pth`) intact and evaluated it head-to-head on all `2,293` unseen validation birds (`39` species, `seed=42`, `600` episodic runs + `2,000` open-set episodes at `thr=0.370`) using GT masks vs. Part B predicted masks (`outputs/part_d_b_ahmed/eval_pred_mask_comparison.json`):

| Part D-b Evaluation Mask Source (`n=2,293`) | 5-Way 1-Shot | 5-Way 5-Shot | Closed-Set Top-1 | Open-Set Acc | Open-Set F1 | Eval Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ground-Truth Masks (`gt_masks`)** | **84.26% ± 0.76%** | **92.93% ± 0.43%** | **83.60%** | **72.30%** | **68.25%** | `51.11 s` (`22.29 ms/img`) |
| **Part B Predicted Masks (`ResNet34-UNet`)** | **83.44% ± 0.78%** | **92.50% ± 0.45%** | **81.30%** | **70.40%** | **65.43%** | `52.13 s` (`22.74 ms/img`) |
| **Transfer Delta (Predicted − GT)** | `-0.82%` | **`-0.43%`** | `-2.30%` | `-1.90%` | `-2.82%` | `+1.02 s` |

The minimal `-0.43%` 5-shot gap confirms that Part B's `92.24%` mIoU masks transfer reliably to Part D-b at inference time without retraining.

---

## 9. Practical Exam Test Scripts & Deliverables Checklist

### 9.1 Exam Scripts & CLI Usage

```bat
REM One-click Windows verification (random validation sample + unseen bird few-shot)
run_pipeline.bat

REM Or run integrated pipeline on a specific exam folder or image
run_pipeline.bat path\to\exam_test_images
```

```bash
# Deliverable 3 — Integrated Test Pipeline (single image or folder)
python main.py predict --input path/to/test_images --output-dir outputs/integrated_pipeline
python scripts/integrated_test_pipeline.py --input path/to/test_images --output-dir outputs/integrated_pipeline

# Deliverable 4 — Individual Bird Few-Shot Test (Anchor vs. N unseen candidates + "no match")
python main.py fewshot --anchor path/to/anchor.jpg --candidates path/to/unseen_candidates --output-dir outputs/individual_test
python scripts/individual_bird_test.py --anchor path/to/anchor.jpg --candidates path/to/unseen_candidates --mode both --output-dir outputs/individual_test

# Standalone out-of-dataset quick test (drop any images into test/test_images/ -> test/custom_test/predictions.csv)
python test/test.py
```

### 9.2 Output Specifications & Verified Live Sample Run (`outputs/integrated_pipeline/pipeline_summary.csv`)
- **Integrated Test Pipeline (`outputs/integrated_pipeline/`):**
  - `<stem>.txt` — Line 1: `bird`, `cat`, or `dog`; Line 2: recognized species or breed.
  - `<stem>_segmentation_mask.png` & `<stem>_segmented_foreground.png` — Colorized 4-class mask and black-BG RGB foreground (all animals).
  - `<stem>_detection.png` — Bounding-box detection visualization (birds only).
  - `pipeline_summary.csv` — Verified saved run: `Sayornis_0002_98596.jpg` -> `bird / Sayornis` (`crop=0.8493`, `seg=0.7761`, `1,490.0 ms`); `Ragdoll_42.jpg` -> `cat / Ragdoll` (`conf=0.9986`, `155.8 ms`); `newfoundland_36.jpg` -> `dog / newfoundland` (`conf=0.9901`, `156.5 ms`).
- **Individual Bird Few-Shot Test (`outputs/individual_test/`):** `result.txt` (matched species or `no match`), `comparison_scores.csv`, and `result.json`.

### 9.3 Practical Exam Deliverables Checklist (1–5) & Deliverable 2 Proof Audit

| Deliverable | Requirement (`ProjectDescriptionFall2026.pdf`) | Status | Evidence / Remaining Owner Notes |
| :-: | :--- | :--- | :--- |
| **1** | Full source code for all parts (data prep, Parts A–E, inference) | **Complete** | `src/data/`, `src/part_{a..e}_*/`, `scripts/`, `main.py`, `test/test.py` |
| **2** | Saved notebook output cells or IDE training screenshots | **Partial** | Saved per-epoch CSV/TXT logs & curves for **all parts (A–E)** + terminal screenshot for Part D-a (`outputs/part_d_a_saif_hendy/trainingTerminalLog.png`) + full Part E `train_log.txt`. **Owner reminder:** Abdelrahman (A), Yousef (B), Saif (C), and Ahmed (D-b) can drop original saved IDE screenshots into their `outputs/` folders if available; otherwise present the recorded logs, histories, and curves to the TA. |
| **3** | Integrated test pipeline (`.txt` + detection + segmentation outputs) | **Complete** | `scripts/integrated_test_pipeline.py`, `main.py predict`, `run_pipeline.bat`, verified in `outputs/integrated_pipeline/` |
| **4** | Individual unseen-bird few-shot test (`Anchor` vs. `N` + `"no match"`) | **Complete** | `scripts/individual_bird_test.py`, `main.py fewshot`, verified in `outputs/individual_test/` |
| **5** | Complete report (data prep, models, times, metrics, visual outputs) | **Complete** | `reports/FINAL_PROJECT_REPORT.md` & `reports/FINAL_PROJECT_REPORT.pdf` (13 figures) |
