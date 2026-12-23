# CV_Proj — Fine-Grained Animal Recognition (Computer Vision Fall '26)

End-to-end 3-stage Computer Vision pipeline for fine-grained recognition of **195 bird species, 9 cat breeds, and 21 dog breeds** (`17,264` total images, `seed=42`, `val_ratio=0.2` leakage-free splits) combining Parent Classification, Multi-Class Semantic Segmentation, Bird Object Detection, and Open-Set Few-Shot Metric Learning.

> **Branch Note:** The previous `main` branch snapshot (`1d8df0f`) is preserved on the [`old-main`](../../tree/old-main) branch.

---

## Trained Model Weights (`checkpoints/`)

Trained `.pth` checkpoints are hosted externally on Google Drive (not stored in Git):

- **Google Drive Folder:** [Link](https://drive.google.com/drive/folders/1x20AvJwPixzI1ICYGdnDPpVaosLfThN-)

Download all 7 checkpoints and place them inside `checkpoints/`:
1. `checkpoints/part_a_abdelrahman_yasser_efficientnet_b0_best.pth`
2. `checkpoints/part_b_yousef_resnet34_unet_best.pth`
3. `checkpoints/part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth`
4. `checkpoints/part_d_a_saif_hendy_resnet18_scratch_cropped_best.pth`
5. `checkpoints/part_d_b_ahmed_resnet18_segmented_best.pth`
6. `checkpoints/part_e_badr_sabry_resnet18_pet_segmented_best.pth`
7. `checkpoints/part_e_badr_sabry_resnet18_pet_raw_best.pth`

---

## Dataset Splits & Verified Results Summary

Fixed splits (`seed=42`, `val_ratio=0.2` in `splits/split_summary.json`): `13,811 / 3,453` (`80.00% / 20.00%`) for Parts A & B; `9,142 / 2,289` master bird detection (`da_safe`: `7,308` train / `597` sel / `613` cal / `620` test); `9,138 / 2,293` (`79.94% / 20.06%`) class-disjoint bird few-shot (`156` train / `39` unseen val species); `4,669 / 1,164` (`80.04% / 19.96%`) cat/dog recognition (`30` breeds).

| Part | Model | Input Type | Train Time | Test / Infer Time | Final Train Metric | Final Val / Test Metric |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Part A** | EfficientNet-B0 | `224x224` padded RGB | `1,909.20 s` (`31.82 m`, 8 ep) | `137.96 s` / `3,453` (`39.95 ms/img`; `3.05 ms` fwd) | `99.94%` acc (`loss 0.2829`) | `99.83%` acc (`99.61%` macro F1) |
| **Part B** | ResNet34-UNet | `256x256` RGB + 4-cls mask | `7,273.66 s` (`121.23 m`, 15 ep) | `138.85 s` / `3,453` (`40.21 ms/img`; `6.33 ms` fwd) | `98.34%` pix acc, `94.37%` mIoU | `97.80%` pix acc, `92.24%` mIoU |
| **Part C** | Faster R-CNN MobileNetV3 | RGB + XYXY boxes (`da_safe`) | `39.3 m` (`2,113.6 s` tr + `219.5 s` va, 6 ep) | `17.6 s` / `620` (`17.94 ms/img`) | `loss 0.4475` | `98.92%` mAP@0.5, `83.58%` mAP@0.5:0.95 |
| **Part D-a** | ResNet-18 (from scratch) | Part C detected crop (`224x224`) | `158.2 m` (`111.0m` S1 + `45.9m` S2) | `7.5 s` / `2,293` (`3.26 ms/img`) | `99.94%` S2 ep acc | `78.48%` 1-shot, `90.58%` 5-shot (`thr=0.355`) |
| **Part D-b** | ResNet-18 + BNNeck | Segmented black-BG (`224x224`) | `2,095.72 s` (`34.93 m`, 12+5 ep) | `19.01 s` / `2,293` (`8.29 ms/img`) | `98.13%` S2 acc | `84.26%` 1-shot, `93.43%` 5-shot (`thr=0.370`) |
| **Part E (Raw)** | ResNet-18 | Original RGB (`224x224`) | `489.67 s` (`8.16 m`, 5 ep) | `11.16 s` / `1,164` (`9.58 ms/img`; `2.58 ms` fwd) | `96.08%` acc (`loss 0.1502`) | `88.57%` acc (`1,031 / 1,164`) |
| **Part E (Seg)** | ResNet-18 | Part B pred-mask black-BG (`224x224`) | `541.72 s` (`9.03 m`, 5 ep) | `17.39 s` / `1,164` (`14.94 ms/img`; `4.52 ms` fwd) | `95.10%` acc (`loss 0.1764`) | `89.43%` acc (`1,041 / 1,164`) |

---

## Master Directory & Team Member Author Table

| Stage / Component | Author | Source Code | Checkpoint (`checkpoints/`) | Outputs (`outputs/`) | Documentation (`reports/`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0** — Data Backbone & Fixed Splits | **Mohamed Hany** (`Moharidy05`) | `src/data/`, `splits/` | — | `splits/split_summary.json` | `reports/pipeline/stage_0_data_and_splits.pdf` |
| **Part A** — Parent Classification (`bird`/`cat`/`dog`) | **Abdelrahman Yasser** | `src/part_a_classification/` | `part_a_abdelrahman_yasser_efficientnet_b0_best.pth` | `outputs/part_a_abdelrahman_yasser/` | `reports/models/part_a_abdelrahman_yasser_efficientnet_b0.pdf` |
| **Part B** — 4-Class Semantic Segmentation | **Yousef** | `src/part_b_segmentation/` | `part_b_yousef_resnet34_unet_best.pth` | `outputs/part_b_yousef/` | `reports/models/part_b_yousef_resnet34_unet.pdf` |
| **Part C** — Bird Object Detection (`da_safe`) | **Saif Hendy** (`saif-hendy`) | `src/part_c_detection/` | `part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth` | `outputs/part_c_saif_hendy/` | `reports/models/part_c_saif_hendy_fasterrcnn_mobilenetv3.pdf` |
| **Part D-a** — Bird Few-Shot (Cropped, From-Scratch) | **Saif Hendy** (`saif-hendy`) | `src/part_d_bird_fewshot/part_d_a/` | `part_d_a_saif_hendy_resnet18_scratch_cropped_best.pth` | `outputs/part_d_a_saif_hendy/` | `reports/models/part_d_a_saif_hendy_resnet18_scratch_cropped.pdf` |
| **Part D-b** — Bird Few-Shot (Segmented Black-BG) | **Ahmed** (`ahmed`) | `src/part_d_bird_fewshot/part_d_b/` | `part_d_b_ahmed_resnet18_segmented_best.pth` | `outputs/part_d_b_ahmed/` | `reports/models/part_d_b_ahmed_resnet18_arcface_segmented.pdf` |
| **Part E (Segmented)** — Cat/Dog Recognition (Part B Masks) | **Badr Sabry** (inference helper: **Mohamed Hany**) | `src/part_e_pet_recognition/train_segmented.py`, `inference.py` | `part_e_badr_sabry_resnet18_pet_segmented_best.pth` | `outputs/part_e_badr_sabry/` | `reports/models/part_e_badr_sabry_resnet18_pet_segmented.pdf` |
| **Part E (Raw)** — Cat/Dog Baseline | **Badr Sabry** | `src/part_e_pet_recognition/train_raw.py`, `scripts/test_pet_models.py` | `part_e_badr_sabry_resnet18_pet_raw_best.pth` | `outputs/part_e_badr_sabry/` | `reports/models/part_e_badr_sabry_resnet18_pet_raw.pdf` |
| **Deliverables 3 & 4** — Unified CLI & Exam Scripts | **Mohamed Hany** (`Moharidy05`) | `main.py`, `run_pipeline.bat`, `scripts/`, `test/test.py` | Auto-loads all 7 checkpoints above | `outputs/integrated_pipeline/`, `outputs/individual_test/` | `reports/pipeline/stage_4_exam_test_scripts.pdf` |

---

## Quick Start

```bat
REM Windows one-click demo (random validation samples + unseen bird few-shot)
run_pipeline.bat

REM Or run on a custom exam folder or image
run_pipeline.bat path\to\exam_test_images
```

```bash
# Deliverable 3 — Integrated End-to-End Pipeline (single image or folder)
python main.py predict --input path/to/image_or_folder --output-dir outputs/integrated_pipeline

# Deliverable 4 — Unseen Bird Anchor vs. N Unseen Candidates (+ "no match")
python main.py fewshot --anchor path/to/anchor.jpg --candidates path/to/unseen_candidates --output-dir outputs/individual_test

# Out-of-dataset custom test folder (drop any images into test/test_images/)
python test/test.py
```

---

## Documentation & Reports (`reports/`)
- **Final TA Submission Report:** `reports/FINAL_PROJECT_REPORT.md` & `reports/FINAL_PROJECT_REPORT.pdf`
- **Compliance & Remaining Items Tracker:** `MISSING_REQUIREMENTS.md`
- **Per-Model Sheets:** `reports/models/` (`.pdf`)
- **Per-Stage Guides:** `reports/pipeline/` (`.pdf`)
- **Evaluation Figures:** `reports/figures/` (`.png`)
