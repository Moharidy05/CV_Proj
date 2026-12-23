# Computer Vision Fall '26 — Final Project Report
## Fine-Grained Animal Recognition (Classification, Multi-Class Segmentation, Object Detection & Few-Shot Learning)

---

## 1. Executive Summary & Team Attribution

This project implements a complete, three-stage Computer Vision pipeline for fine-grained recognition across **17,264 images** spanning **225 animal subcategories** (`195` bird species, `9` cat breeds, and `21` dog breeds). Given an unconstrained input image, the system:
1. Classifies the parent animal class (`bird`, `cat`, or `dog`) in **Stage 1 (Part A)**.
2. Extracts a 4-class semantic segmentation mask (`background`, `bird`, `cat`, `dog`) in **Stage 2a (Part B)** for all animals and detects/crops the bird bounding box in **Stage 2b (Part C)** for birds.
3. Recognizes the exact fine-grained species or breed in **Stage 3** using parallel **cropped vs. segmented** bird few-shot encoders (**Parts D-a & D-b**) and **segmented vs. raw** cat/dog classifiers (**Part E**), while supporting open-set unseen-species matching with calibrated `"no match"` rejection.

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
| 88.92% seg / 89.43% r |  | (Ahmed)                  |                    |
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
| **Mohamed Hany** | Stage 0 Data Backbone & Splits, Part E Inference Helper, Unified CLI & Exam Scripts | `src/data/`, `splits/`, `src/part_e_pet_recognition/inference.py`, `main.py`, `scripts/`, `run_pipeline.bat` | Orchestrates all 7 checkpoints | `outputs/integrated_pipeline/`, `outputs/individual_test/` |
| **Abdelrahman Yasser** | **Part A** — Stage 1 Parent Classification (`bird`, `cat`, `dog`) | `src/part_a_classification/{model,train,inference}.py` | `part_a_abdelrahman_yasser_efficientnet_b0_best.pth` | `outputs/part_a_abdelrahman_yasser/` |
| **Yousef** | **Part B** — Stage 2 Multi-Class Semantic Segmentation (`0..3`) | `src/part_b_segmentation/{model,metrics,train,inference}.py` | `part_b_yousef_resnet34_unet_best.pth` | `outputs/part_b_yousef/` |
| **Saif Hendy** (`saif-hendy`) | **Part C** — Stage 2 Bird Object Detection (`da_safe`) & **Part D-a** — Stage 3 Cropped Bird Few-Shot (From-Scratch) | `src/part_c_detection/`, `splits/part_d_a_safe_detector/`, `src/part_d_bird_fewshot/part_d_a/` | `part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth`, `part_d_a_saif_hendy_resnet18_scratch_cropped_best.pth` | `outputs/part_c_saif_hendy/`, `outputs/part_d_a_saif_hendy/` |
| **Ahmed** (`ahmed`) | **Part D-b** — Stage 3 Segmented Bird Few-Shot (Black-BG) | `src/part_d_bird_fewshot/part_d_b/{model,metrics,train,inference}.py` | `part_d_b_ahmed_resnet18_segmented_best.pth` | `outputs/part_d_b_ahmed/` |
| **Badr Sabry** | **Part E** — Stage 3 Cat & Dog Breed Recognition (Raw & Segmented) | `src/part_e_pet_recognition/{train_raw,train_segmented}.py`, `scripts/test_{pet_models,segmentation}.py` | `part_e_badr_sabry_resnet18_pet_segmented_best.pth`, `part_e_badr_sabry_resnet18_pet_raw_best.pth` | `outputs/part_e_badr_sabry/` |

---

## 2. Dataset & Fixed Split Strategy

All splits are generated once deterministically (`seed=42`, `val_ratio=0.2`) by `src/data/create_splits.py` and recorded in `splits/split_summary.json` and `splits/*.csv`, ensuring zero cross-stage data leakage.

### 2.1 Dataset Composition (`17,264` Total Images, `225` Subclasses)

| Parent Class | Total Images | Share | Subclasses | Master Train (80.00%) | Master Val (20.00%) | Annotations Available |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Bird** | 11,431 | 66.21% | 195 species | 9,142 | 2,289 | Images, Masks, Bounding Boxes |
| **Dog** | 4,119 | 23.86% | 21 breeds | 3,300 | 819 | Images, Masks |
| **Cat** | 1,714 | 9.93% | 9 breeds | 1,369 | 345 | Images, Masks |
| **Total** | **17,264** | **100.00%** | **225** | **13,811** | **3,453** | |

### 2.2 Per-Task Leakage-Free Splits

| Task | Manifest Files | Train Split | Validation / Test Split | Split Guarantee |
| :--- | :--- | :--- | :--- | :--- |
| **Part A** (Classification) | `splits/part_a_classification_{train,val}.csv` | 13,811 (**80.00%**) | 3,453 (**20.00%**) | Stratified on `parent__subclass` |
| **Part B** (Segmentation) | `splits/part_b_segmentation_{train,val}.csv` | 13,811 (**80.00%**) | 3,453 (**20.00%**) | Identical master split (100% masks) |
| **Part C** (Bird Detection) | `splits/part_c_detection_*.csv` + `splits/part_d_a_safe_detector/` | 7,308 (`da_safe` train, 156 sp.) | 597 sel / 613 cal / 620 test (+ 2,293 novel sp.) | Zero overlap with Part D unseen validation species |
| **Part D** (Bird Few-Shot) | `splits/part_d_bird_fewshot_{train,val}.csv` | 9,138 (**79.94%**, **156 species**) | 2,293 (**20.06%**, **39 unseen species**) | **Class-disjoint** (`0` species overlap) |
| **Part E** (Pet Recognition) | `splits/part_e_pet_recognition_{train,val}.csv` | 4,669 (**80.04%**, 30 breeds) | 1,164 (**19.96%**, 30 breeds) | Master-split subset (`9` cat + `21` dog breeds) |

### 2.3 Shared Image Preprocessing (`src/data/preprocessing.py`)
- **Aspect-ratio square padding (`pad_to_square`):** Pads non-square images with black borders before resizing to `224 x 224` for Parts A, D, and E so subtle fine-grained geometry (beaks, ears, posture) is never distorted.
- **Multi-class mask unification (`mask_to_multiclass`):** Maps Oxford-IIIT Pet trimaps (`{1: fg, 2: bg, 3: border}` -> `fg = 1 | 3`) and binary bird masks (`> 0`) into `{0: background, 1: bird, 2: cat, 3: dog}`.
- **Black-background foreground extraction (`apply_seg_mask`):** Retains original RGB animal pixels matching the target class ID and zeroes all non-target pixels to `(0, 0, 0)` for Parts D-b and E.
- **Padded bounding-box crop (`crop_bird`):** Crops `[x1, y1, x2, y2]` with `+5%` padding clipped to image boundaries for Part D-a.

---

## 3. Models & Techniques Used (Parts A–E)

| # | Model | Architecture | Loss & Optimization | Key Design Choice |
| :-: | :--- | :--- | :--- | :--- |
| **a** | **Part A** (`EfficientNet-B0`) | Pretrained EfficientNet-B0 (`1280 -> 3`, 4.01M params) | Inverse-frequency class-weighted `CrossEntropyLoss(label_smoothing=0.05)`, AdamW (`1e-4` / `1e-3`), CosineAnnealingLR, 8 ep, AMP | Inverse-frequency weighting offsets 66% / 24% / 10% parent class imbalance |
| **b** | **Part C** (`Faster R-CNN`) | Pretrained MobileNetV3-Large FPN (`COCO_V1`, 2 classes, 18.93M params) | Multi-task RPN + ROI box/cls losses, SGD (`lr=0.01`, momentum `0.9`), 300-iter warmup + cosine, 10 ep (`da_safe`), AMP | Strictly excludes all 39 Part D validation species from detector training; frozen crop threshold `0.0` |
| **c** | **Part B** (`ResNet34-UNet`) | Pretrained ResNet-34 encoder + 4-stage transposed-conv U-Net decoder (`256x256 -> 4 ch`) | `0.5 * CrossEntropyLoss + 0.5 * MultiClassDiceLoss`, AdamW (`1e-4` / `1e-3`), CosineAnnealingLR, 15 ep, AMP | Direct `256x256` resize + nearest-neighbor upscaling back to original `(H, W)` |
| **d** | **Part D-a** (Cropped Few-Shot — Saif Hendy) | **From-scratch** ResNet-18 (`weights=None`, 11.18M params) -> 512-d L2 emb on Part C detected crops | Stage 1 CosineClassifier (`s=16`, 100 ep, SGD `lr=0.1`) on 130 `train_base` sp. + Stage 2 5-way 5-shot Proto (20 ep, SGD `lr=0.005`, best ep 16) | Strictly 0 pretrained weights (`da_fewshot_v1`); threshold frozen at `0.355` on 26 `val_internal` species before one-time `val_official` eval |
| **e** | **Part D-b** (Segmented Few-Shot — Ahmed) | Pretrained ResNet-18 + BNNeck -> 512-d L2 emb (`mode="segmented"`) | Stage 1 FP32-safe ArcFace (`s=24, m=0.25`, 12 ep) + Stage 2 5-way 5-shot episodic Prototypical fine-tuning (5 ep), AdamW, AMP | Trained on pure black-background segmented birds; calibrated open-set threshold (`thr=0.370`) |
| **f** | **Part E Raw** (Pet Baseline) | Pretrained ResNet-18 (`512 -> 30`) | `CrossEntropyLoss`, Adam (`lr=1e-4`), 5 ep, `batch_size=16` | Unsegmented original cat/dog baseline across 30 breeds |
| **g** | **Part E Segmented** (Pet Primary) | Pretrained ResNet-18 (`512 -> 30`) | `CrossEntropyLoss`, Adam (`lr=1e-4`), 5 ep, `batch_size=16` | Trained on segmented black-background pets matching Stage 2 pipeline output |

---

## 4. Training & Testing Execution Times

All local training and evaluation timings below were measured on an **NVIDIA GeForce RTX 3050 (6 GB VRAM)** using `torch 2.6.0+cu124` (teammate reference runs noted in parentheses where applicable).

| Model | Total Training Time | Validation / Test Set Size | Total Validation Time | Avg Inference Latency |
| :--- | :--- | ---: | :--- | :--- |
| **Part A** (`EfficientNet-B0`) | **1,909.20 s** (`31.82 min`, 8 ep; Colab T4 ref: `978.89 s`) | 3,453 val images | **57.14 s** | **16.55 ms/image** (T4 ref: `8.33 ms`) |
| **Part B** (`ResNet34-UNet`) | **7,276.2 s** (`121.27 min`, 15 ep) | 3,453 val images | `~53 s/epoch` | **83.01 ms/image** (RTX 4050 ref: `71.46 ms`) |
| **Part C** (`Faster R-CNN MobileNetV3`) | **~4,212 s** (`70.2 min`, 10 ep, RTX 3050 4 GB) | 620 official test images | **10.7 s** | **11.85 ms/image** batched |
| **Part D-a** (`ResNet-18` From-Scratch, Cropped — Saif Hendy) | **9,492 s** (`158.2 min`: `111.0m` S1 + `45.9m` S2, RTX 3050 4 GB) | 2,293 `val_official` crops | **7.50 s** | **3.26 ms/image** batched (**2.96–6.56 ms** encoder; `64.6 ms` end-to-end w/ Part C) |
| **Part D-b** (`ResNet-18`, Segmented — Ahmed) | **2,095.72 s** (`34.93 min`, 12+5 ep, RTX 3050 6 GB) | 2,293 unseen val images | **19.01 s** | **8.29 ms/image** |
| **Part E Raw** (`ResNet-18`, 30 breeds) | `[Not logged in teammate script — 5 ep]` | 1,164 val images | **50.30 s** | **43.21 ms/image** |
| **Part E Segmented** (`ResNet-18`, 30 breeds) | `[Not logged in teammate script — 5 ep]` | 1,164 val images | **40.00 s** | **34.36 ms/image** |

---

## 5. Part A — Parent Classification Results

- **Split Percentage:** **80.00%** Train (`13,811` images) / **20.00%** Validation (`3,453` images).
- **Best Checkpoint:** Epoch 8 / 8 (`checkpoints/part_a_abdelrahman_yasser_efficientnet_b0_best.pth`).
- **Training / Validation Accuracy (Ep 8):** **99.94%** / **99.83%** (`outputs/part_a_abdelrahman_yasser/training_history.csv`).
- **Validation Predictions CSV:** `outputs/part_a_abdelrahman_yasser/part_a_val_predictions.csv`.

| Class | Validation Samples | Correct | Per-Class Accuracy (Recall) |
| :--- | ---: | ---: | ---: |
| **Bird** | 2,289 | 2,287 | **99.91%** |
| **Cat** | 345 | 342 | **99.13%** |
| **Dog** | 819 | 818 | **99.88%** |
| **Overall (Macro F1: 99.61%)** | **3,453** | **3,447** | **99.83%** *(Colab T4 ref: 99.88%)* |

![Part A Parent Classification Validation Predictions](figures/part_a_classification_samples.png)

![Part A Validation Confusion Matrix](figures/part_a_confusion_matrix.png)

![Part A Training Curves](figures/part_a_training_curves.png)

---

## 6. Part B — 4-Class Semantic Segmentation Results

- **Split Percentage:** **80.00%** Train (`13,811` images) / **20.00%** Validation (`3,453` images).
- **Best Checkpoint:** Epoch 15 / 15 (`checkpoints/part_b_yousef_resnet34_unet_best.pth`).
- **Training & Validation Metrics (`outputs/part_b_yousef/training_history.csv`):**

| Split | Loss | Pixel Accuracy | Mean IoU (`mIoU`) | Mean Dice (`mDice`) | Background IoU | Bird IoU | Cat IoU | Dog IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train (Ep 15)** | 0.0640 | 98.34% | 94.37% | — | — | — | — | — |
| **Validation (Ep 15)** | **0.0820** | **97.80%** | **92.24%** | **95.94%** | **97.25%** | **89.98%** | **90.45%** | **91.27%** |

![Part B Multi-Class Semantic Segmentation Samples](figures/part_b_segmentation_samples.png)

![Part B Segmentation Training Curves](figures/part_b_training_curves.png)

---

## 7. Part C — Bird Object Detection Results

- **Protocol:** `da_safe` leakage-free split (`7,308` train / `597` selection / `613` calibration / `620` official test).
- **Checkpoint:** `checkpoints/part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth` (run `20261210-033950_da-safe-e10`, Epoch 10 / 10, frozen `crop_score_thr = 0.0`, `0%` no-detection rate).

| Evaluation Subset | Images | mAP@0.5 | mAP@0.75 | mAP@0.5:0.95 | Precision | Recall | F1 | Top-Box Mean IoU | Top-Box IoU ≥ 0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Official `test` (submitted model, 10 ep)** | 620 | **99.88%** | **94.85%** | **84.93%** | **99.20%** | **99.68%** | **99.44%** | **91.11%** | **99.35%** |
| `calibration` (10 ep) | 613 | 99.01% | 95.44% | 84.83% | 99.35% | 99.67% | 99.51% | 91.40% | 99.51% |
| `selection` (Ep 10 best) | 597 | 98.98% | 94.30% | 85.51% | 99.00% | 99.50% | 99.25% | 91.68% | 99.33% |
| `train_sample` (600 training images, 10 ep) | 600 | 99.00% | 98.99% | 91.75% | 99.83% | 99.83% | 99.83% | 94.54% | 99.83% |
| *Separate 6-ep run (`test`, reference only, not submitted)* | *620* | *98.92%* | *94.30%* | *83.58%* | *98.56%* | *99.19%* | *98.87%* | *90.63%* | *99.03%* |

*Training log, history and curves of the submitted run: `outputs/part_c_saif_hendy/submitted_10ep_run/`. The other files in `outputs/part_c_saif_hendy/` belong to the separate 6-epoch reference run.*

![Part C Bird Detection Official Test Predictions](figures/part_c_detection_samples_10ep.png)

![Part C Detection Training Curves](figures/part_c_training_curves_10ep.png)

---

## 8. Parts D & E — Fine-Grained Recognition Results

### 8.1 Part D — Bird Few-Shot Recognition: Cropped vs. Segmented (39 Unseen Species)

| Experiment | Author | Input Mode | Backbone | 5-Way 1-Shot | 5-Way 5-Shot | Closed-Set Top-1 | Open-Set Acc | Open-Set F1 (P / R) | `"no match"` Thr |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Part D-a** (`val_official`) | **Saif Hendy** | Part C detected crop | **From-scratch** ResNet-18 (`weights=None`) | **78.48% ± 0.62%** | **90.58% ± 0.35%** | **76.70%** | **67.95%** | **62.42%** (`63.6% / 61.3%`) | `0.355` (frozen on `val_internal`) |
| *Part D-a (`val_internal`, 26 sp.)* | *Saif Hendy* | *Part C detected crop* | *From-scratch ResNet-18* | *79.67% ± 0.62%* | *91.51% ± 0.35%* | *78.30%* | *70.85%* | *64.66% (`69.7% / 60.3%`)* | *`0.355`* |
| **Part D-b** (`val_official`) | **Ahmed** | Segmented black-BG (`mode="segmented"`) | Pretrained ResNet-18 + BNNeck | **84.26% ± 0.76%** | **93.43% ± 0.39%** | **84.30%** | **73.50%** | **69.53%** (`70.3% / 68.8%`) | `0.370` |

**Observation:** Part D-a achieves **90.58% 5-way 5-shot** on 39 completely unseen bird species with **zero pretrained weights** (strictly from scratch under the `da_fewshot_v1` leakage-free protocol), while Part D-b (Ahmed) leverages ImageNet initialization + BNNeck ArcFace on black-background segmented birds to reach **93.43% 5-way 5-shot** and **69.53% open-set F1**. Combining both complementary branches in `--mode both` delivers strong open-set separation on raw unseen photos.

![Part D Bird Few-Shot Cropped vs. Segmented & Unseen Anchor Comparison](figures/part_d_fewshot_comparison.png)

![Part D-a Stage 1 From-Scratch Representation Learning Curves](figures/part_d_a_curves_stage1.png)

![Part D-a Stage 2 Episodic Prototypical Fine-Tuning Curves](figures/part_d_a_curves_stage2.png)

![Part D-b Segmented Bird Few-Shot Training Curves](figures/part_d_b_training_curves.png)

### 8.2 Live Unseen Anchor Few-Shot Evaluation (`scripts/individual_bird_test.py`)
Evaluated on unseen validation species from `splits/part_d_bird_fewshot_val.csv` in `--mode both` (combining Saif Hendy's Part C + Part D-a and Yousef's Part B + Ahmed's Part D-b, ensemble threshold `0.3625`):
- **True Match Case (`Anchor = American_Pipit` vs. 5 unseen species including `American_Pipit`):**
  - `#1 American_Pipit`: **`0.6026`** (`crop=0.511, seg=0.694`) | `#2 Brown_Creeper`: `0.1736` | `#3 California_Gull`: `0.1369` | `#4 Blue_winged_Warbler`: `0.1274` | `#5 Brandt_Cormorant`: `0.0680`
  - **Predicted Output:** **`American_Pipit`** (margin `+0.429` over runner-up).
- **No-Match Case (`Anchor = American_Pipit` vs. 3 other unseen species):**
  - `#1 Brown_Creeper`: `0.1253` (`< 0.3625`) | `#2 Blue_winged_Warbler`: `0.0658` | `#3 Brandt_Cormorant`: `-0.0078`
  - **Predicted Output:** **`no match`**.

### 8.3 Part E — Cat & Dog Breed Recognition: Raw vs. Segmented (30 Breeds, `1,164` Val Images)

| Experiment | Input Mode | Overall Val Accuracy | Cat Accuracy (`9` breeds, `345` imgs) | Dog Accuracy (`21` breeds, `819` imgs) | Val Latency |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Part E Raw** (Baseline) | Original RGB (`mode="raw"`) | **89.43%** (`1,041 / 1,164`) | **90.43%** (`312 / 345`) | **89.01%** (`729 / 819`) | `43.21 ms/img` |
| **Part E Segmented** (Primary) | Black-BG foreground (`mode="segmented"`) | **88.92%** (`1,035 / 1,164`) | **90.14%** (`311 / 345`) | **88.40%** (`724 / 819`) | `34.36 ms/img` |

**Observation:** Both models achieve ~89% Top-1 accuracy across 30 fine-grained breeds in 5 epochs. Segmenting out the background retains virtually identical accuracy (`-0.51%` gap) while preventing reliance on indoor/outdoor scene shortcuts.

![Part E Cat & Dog Recognition: Raw vs. Segmented Visual Comparison](figures/part_e_pet_comparison.png)

![Part E Validation Accuracy Bar Chart: Raw vs. Segmented](figures/part_e_accuracy_chart.png)

### 8.4 Training vs. Validation Accuracy of the Recognition Models

| Model | Training Accuracy | Validation Accuracy | Training Record |
| :--- | :--- | :--- | :--- |
| **Part D-a** Stage 1 (Ep 65) | 98.19% (130-way classification) | 77.80% / 90.40% (5-way 1-shot / 5-shot, `val_internal`) | `outputs/part_d_a_saif_hendy/history_stage1.csv`, `train_log.txt` |
| **Part D-a** Stage 2 (Ep 16, submitted) | 99.94% (5-way 5-shot episodes) | **78.48% / 90.58%** (5-way 1-shot / 5-shot, `val_official`) | `outputs/part_d_a_saif_hendy/history_stage2.csv`, `trainingTerminalLog.png` |
| **Part D-b** Stage 1 (Ep 12) | 92.27% (ArcFace classification) | 81.90% / 93.15% (5-way 1-shot / 5-shot) | `outputs/part_d_b_ahmed/training_history.csv` |
| **Part D-b** Stage 2 (Ep 5, submitted) | 98.13% (5-way 5-shot episodes) | **84.26% / 93.43%** (5-way 1-shot / 5-shot) | `outputs/part_d_b_ahmed/training_history.csv` |
| **Part E Raw** (submitted) | 98.76% (`4,611 / 4,669`)* | **89.43%** (`1,041 / 1,164`) | Not logged during training |
| **Part E Segmented** (submitted) | 97.97% (`4,574 / 4,669`)* | **88.92%** (`1,035 / 1,164`) | Not logged during training |

*\* Measured after training by running the submitted checkpoint on the training split without augmentation.*

### 8.5 Segmented Models on Part B's Predicted Masks

The segmented models were trained, and scored in 8.1 and 8.3, with ground-truth masks. The test pipeline has no ground truth and feeds them Part B's **predicted** masks, so the same submitted checkpoints were also scored that way, with no retraining and the frozen `0.370` threshold:

| Model | Metric | Ground-Truth Masks | Part B Predicted Masks |
| :--- | :--- | ---: | ---: |
| **Part D-b** (`2,293` images, 39 unseen species) | 5-Way 1-Shot | 84.25% | **83.46% ± 0.78%** |
| | 5-Way 5-Shot | 93.42% | **93.12% ± 0.38%** |
| | Open-Set Accuracy | 73.50% | **72.10%** |
| | Open-Set F1 | 69.53% | **68.12%** |
| **Part E Segmented** (`1,164` images) | Overall Accuracy | 88.92% | **87.80%** (`1,022 / 1,164`) |
| | Cat Accuracy | 90.14% | **89.28%** (`308 / 345`) |
| | Dog Accuracy | 88.40% | **87.18%** (`714 / 819`) |

Predicted masks cost 0.3–1.2 percentage points in recognition accuracy and 1.4 points in open-set accuracy and F1. Part B was trained on the shared master split, so it had already seen `1,834` of the `2,293` Part D-b photos (not their species labels); none of the Part E validation photos were in its training set.

---


### 9 One-Click Windows Verification (`run_pipeline.bat`)
```bat
REM Run full integrated pipeline + unseen bird few-shot demo
run_pipeline.bat

REM Or run integrated pipeline on a specific exam test folder or image
run_pipeline.bat path\to\exam_test_images
```

### 9.1 Unified Root CLI (`main.py`) & Official Scripts (`scripts/`)
```bash
# Deliverable 3 — Integrated Test Pipeline (single image or folder)
python main.py predict --input path/to/test_images --output-dir outputs/integrated_pipeline
# Equivalent direct call:
python scripts/integrated_test_pipeline.py --input path/to/test_images --output-dir outputs/integrated_pipeline

# Deliverable 4 — Individual Bird Few-Shot Test (Anchor vs. N unseen candidates)
python main.py fewshot --anchor path/to/anchor.jpg --candidates path/to/unseen_candidates --output-dir outputs/individual_test
# Equivalent direct call:
python scripts/individual_bird_test.py --anchor path/to/anchor.jpg --candidates path/to/unseen_candidates --mode both --output-dir outputs/individual_test
```

### 9.2 Output File Specifications
- **Integrated Test Pipeline (`outputs/integrated_pipeline/`):**
  - `<stem>.txt` — Exact 2-line format: Line 1 = `bird`, `cat`, or `dog`; Line 2 = predicted species/breed.
  - `<stem>_segmentation_mask.png` — Colorized 4-class segmentation mask (all animals).
  - `<stem>_segmented_foreground.png` — RGB foreground on pure black background.
  - `<stem>_detection.png` — Bounding box detection visualization (birds only).
  - `pipeline_summary.csv` — Full per-image log including both cropped & segmented bird predictions and inference times.
- **Individual Bird Few-Shot Test (`outputs/individual_test/`):**
  - `result.txt` — Closest matching unseen bird category, or `no match`.
  - `comparison_scores.csv` — Ranked cosine similarities for every candidate.
  - `result.json` — Complete similarity scores, threshold, match flag, and runtime.
- **Live End-to-End Verification Samples (`outputs/integrated_pipeline/`):**
  - `bird_Mourning_Warbler_0057_795342.jpg` -> `bird` / `Mourning_Warbler` (`crop=0.8594`, `seg=0.7605`)
  - `cat_Maine_Coon_33.jpg` -> `cat` / `Maine_Coon`
  - `dog_staffordshire_bull_terrier_45.jpg` -> `dog` / `american_pit_bull_terrier`
