# CV_Proj — Fine-Grained Animal Recognition (Computer Vision Fall '26)

End-to-end 3-stage Computer Vision pipeline for fine-grained recognition of **195 bird species, 9 cat breeds, and 21 dog breeds** (`17,264` total images, `seed=42` leakage-free splits) combining Parent Classification, Multi-Class Semantic Segmentation, Bird Object Detection, and Open-Set Few-Shot Metric Learning.

> **Branch Note:** The previous `main` branch snapshot (`1d8df0f`) is preserved on the [`old-main`](../../tree/old-main) branch.

---

## Trained Model Weights (`checkpoints/`)

Trained `.pth` checkpoints are hosted externally on Google Drive (not stored in Git):

- **Google Drive Folder:** `[[Link](https://drive.google.com/drive/folders/1x20AvJwPixzI1ICYGdnDPpVaosLfThN-)]`

Download all 7 checkpoints and place them inside `checkpoints/`:
1. `checkpoints/part_a_abdelrahman_yasser_efficientnet_b0_best.pth`
2. `checkpoints/part_b_yousef_resnet34_unet_best.pth`
3. `checkpoints/part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth`
4. `checkpoints/part_d_a_saif_hendy_resnet18_scratch_cropped_best.pth`
5. `checkpoints/part_d_b_ahmed_resnet18_segmented_best.pth`
6. `checkpoints/part_e_badr_sabry_resnet18_pet_segmented_best.pth`
7. `checkpoints/part_e_badr_sabry_resnet18_pet_raw_best.pth`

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
| **Part E (Segmented)** — Cat/Dog Recognition | **Badr Sabry** (inference helper: **Mohamed Hany**) | `src/part_e_pet_recognition/train_segmented.py`, `inference.py` | `part_e_badr_sabry_resnet18_pet_segmented_best.pth` | `outputs/part_e_badr_sabry/` | `reports/models/part_e_badr_sabry_resnet18_pet_segmented.pdf` |
| **Part E (Raw)** — Cat/Dog Baseline | **Badr Sabry** | `src/part_e_pet_recognition/train_raw.py`, `scripts/test_pet_models.py` | `part_e_badr_sabry_resnet18_pet_raw_best.pth` | `outputs/part_e_badr_sabry/` | `reports/models/part_e_badr_sabry_resnet18_pet_raw.pdf` |
| **Deliverables 3 & 4** — Unified CLI & Exam Scripts | **Mohamed Hany** (`Moharidy05`) | `main.py`, `run_pipeline.bat`, `scripts/` | Auto-loads all 7 checkpoints above | `outputs/integrated_pipeline/`, `outputs/individual_test/` | `reports/pipeline/stage_4_exam_test_scripts.pdf` |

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
```

---

## Documentation & Reports (`reports/`)
- **Final TA Submission Report:** `reports/FINAL_PROJECT_REPORT.md` & `reports/FINAL_PROJECT_REPORT.pdf`
- **Per-Model Sheets:** `reports/models/` (`.pdf`)
- **Per-Stage Guides:** `reports/pipeline/` (`.pdf`)
- **Evaluation Figures:** `reports/figures/` (`.png`)
