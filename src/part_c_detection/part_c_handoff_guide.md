# Part C: Bird Object Detection — Documentation & Developer Handoff

All numbers below are read from the run folder
`outputs/part_c/runs/20261210-033950_da-safe-e10/` (`config.json`, `train_log.txt`,
`training_history.csv`, `eval/best/*.json`, `fewshot_crops/detected_crops.csv`).

## 1. Current Status

**Status:** Complete. Approved for pipeline integration and as the Part D-a crop source.

**Model:** Faster R-CNN, MobileNetV3-Large FPN backbone (torchvision `fasterrcnn_mobilenet_v3_large_fpn`), 2 classes (`background`, `bird`)

**Final checkpoint:** run `20261210-033950_da-safe-e10`, epoch 10, picked on the checkpoint-selection subset

**Official test results (620 held-out images):** **mAP@0.5 `0.9988`** | **mAP@0.5:0.95 `0.8493`** | **Precision `0.9920`** / **Recall `0.9968`** (score ≥ 0.5, IoU ≥ 0.5) | **Mean IoU of the top box `0.9111`**

**Frozen crop threshold:** `0.0` (always crop the top box; see Section 7)

**Inference speed (RTX 3050 Laptop GPU):** `11.8 ms/image` model time in batches of 4 on the test set; about `50 ms/image` (median) for one `detect_bird()` call on a single image (see Section 5)

**Leakage protocol:** `da_safe`. The detector never saw any Part D-a validation image or species, in training, checkpoint selection or threshold calibration.

## 2. Repository & Artifact Locations

| Asset | Path | Tracked in Git? | Notes |
| ----- | ----- | ----- | ----- |
| **Module code** | `src/part_c_detection/` | Yes | `model.py`, `dataset.py`, `protocol.py`, `train.py`, `evaluate.py`, `metrics.py`, `inference.py`, `make_crops.py` |
| **Leakage-safe split** | `splits/part_d_a_safe_detector/` | Yes | `checkpoint_selection.csv` (597), `crop_threshold_calibration.csv` (613), `final_detector_test.csv` (620), `README.md` |
| **Final weights** | `outputs/part_c/runs/20261210-033950_da-safe-e10/checkpoints/best.pth` | **No** (151.8 MB) | Download from Google Drive (Section 11) |
| **Frozen crop threshold** | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/crop_threshold.json` | **No** | Download from Google Drive; read automatically by `load_detector()` |
| **Run config** | `outputs/part_c/runs/20261210-033950_da-safe-e10/config.json` | **No** | Hyperparameters, split hashes, environment |
| **Training outputs** | `outputs/part_c/runs/20261210-033950_da-safe-e10/` | No | `train_log.txt`, `training_history.csv`, `training_curves.png`, `val_samples/epoch_01..10/` |
| **Evaluation outputs** | `.../eval/best/` | No | `{calibration,test,novel_species,train_sample}_metrics.json`, per-image CSVs, `samples_*/` |
| **Part D-a crops** | `.../fewshot_crops/` | No (370 MB) | `train/<species>/`, `val/<species>/`, `detected_crops.csv` |
| **Old baseline run** | `checkpoints/part_c_detector_{best,last}.pth`, `outputs/part_c/` | No | First 3-epoch run on the original split. Kept for comparison only. |

## 3. Model & Architecture

| Item | Value |
| ----- | ----- |
| Detector | Faster R-CNN with MobileNetV3-Large + FPN backbone |
| Initialization | COCO weights (`COCO_V1`); box predictor replaced with a new 2-class head (1024→2 classes, 1024→8 box deltas) |
| Fine-tuning | **Full**: `trainable_backbone_layers=6` (all backbone stages), FPN, RPN and ROI heads. **18,930,229 trainable parameters** (backbone 2,947,552; FPN 1,467,392; RPN 609,355; ROI heads 13,905,930) |
| Normalization | `FrozenBatchNorm2d` (46 layers) in both the COCO build and the checkpoint-loading build, so training and inference use identical BN statistics |
| Input size | `min_size=480`, `max_size=640` (resizing and normalization happen inside the model; boxes are in original-image pixels) |
| Output | Up to 10 boxes per image with score ≥ 0.01 (needed for mAP); the pipeline uses only the top-scoring box (one bird per image) |

Pretrained weights in Part C follow the team's understanding of the course policy:
pretrained weights are allowed in Part C provided the model is fine-tuned, which it is (every layer is trained).
The official `ProjectDescriptionFall2026.pdf` does not mention pretrained weights either way.

## 4. Data Preparation & Leakage-Safe Protocol (`da_safe`, Option A)

### 4.1 The problem in the original splits

The shared splits (`src/data/create_splits.py`, seed 42) build Part C from a per-species 80/20 split of all
11,431 bird images (9,142 train / 2,289 val, 195 species). Part D-a uses a **species-disjoint** split of the same
images (9,138 train / 156 species, 2,293 val / 39 species).

Every Part D-a validation image is also in Part C: **1,834 in Part C train and 459 in Part C val**.
A detector trained on the original Part C split would have learned box regression on the exact images (and all 39 species)
later used to validate Part D-a. That makes D-a validation crops unrealistically clean, and the threshold and checkpoint
selection would also have been tuned partly on those images.

### 4.2 The `da_safe` split (one detector for Part C and Part D-a)

All 11,431 images fall into exactly one role:

| Role | Source | Images | Species | Used for |
| ----- | ----- | -----: | -----: | ----- |
| `train` | `part_c_detection_train.csv` minus Part D-a val | 7,308 | 156 | gradient updates |
| `selection` | `part_d_a_safe_detector/checkpoint_selection.csv` | 597 | 156 | picking the best epoch |
| `calibration` | `part_d_a_safe_detector/crop_threshold_calibration.csv` | 613 | 156 | choosing the crop threshold (once) |
| `test` | `part_d_a_safe_detector/final_detector_test.csv` | 620 | 156 | **official Part C results** (evaluated once) |
| `novel_species` | `part_d_bird_fewshot_val.csv` | 2,293 | 39 | report only, after everything was frozen |
| **Total** | | **11,431** | 195 | |

* **No Part D-a validation species is in `train`.** The detector has never seen those 39 species, which matches the Individual Test Script (unseen categories).
* **The three small subsets** partition the 1,830 Part C val images that are not in Part D-a val. They are stratified per species with seed 42 (`numpy.default_rng`). Per species with 8 / 9 / 10 / 11 / 12 images, the split is 2/3/3, 3/3/3, 3/3/4, 3/4/4 and 4/4/4 images (selection / calibration / test). The recipe is in `splits/part_d_a_safe_detector/README.md` and reproduces the files exactly.
* **Part D-a's own split is unchanged.** The detector does train on 7,308 Part D-a *training* images. That is allowed: no D-a metric is computed on them.

### 4.3 Guardrails in code

* **`protocol.check_protocol()`** runs every time splits are loaded. It raises an error unless:
  * every role has its exact image count;
  * roles share no images;
  * no Part D-a validation image is in `train` / `selection` / `calibration` / `test`;
  * no Part D-a validation species is in `train`.
* **SHA-256 hashes** of every split CSV are stored in `config.json`, and `train.py --resume` refuses to continue if any manifest changed.
* **`evaluate.py` is write-once.** `crop_threshold.json`, `test_metrics.json` and `novel_species_metrics.json` are never overwritten. Test and novel-species evaluation refuse to run before the threshold is frozen.
* **`make_crops.py` checks the detector.** It refuses any checkpoint not trained under `da_safe`, including the old baseline. It refuses to write the CSV if any Part D-a validation row was in the detector's training set, and records the detector's protocol, run ID and threshold source on every row.
* **The baseline is protected.** The old run's checkpoints and outputs can never be written to or resumed (all 53 files verified unchanged by SHA-256).

## 5. Training Configuration & Timing

| Setting | Value |
| ----- | ----- |
| Optimizer | SGD, lr `0.01`, momentum `0.9`, weight decay `1e-4`, gradient clipping at norm `10.0` |
| Schedule | Linear warm-up over the first 300 iterations of epoch 1, then `CosineAnnealingLR` (T_max = 10, eta_min = 1e-4), stepped once per epoch |
| Epochs / batch size | `10` / `4` (1,827 iterations per epoch) |
| Mixed precision | AMP (`float16` autocast + GradScaler) |
| Augmentation | Colour jitter (brightness/contrast/saturation 0.2) and horizontal flip (p = 0.5, box mirrored) |
| Seed / determinism | `42` for Python, NumPy, PyTorch, CUDA and DataLoader. `cudnn.deterministic=True`, `benchmark=False`. GPU `roi_align` backward and AMP still allow tiny run-to-run differences. |
| Checkpoint selection | Highest mAP@0.5:0.95 on the 597-image `selection` subset |
| Environment | Python 3.11.9, torch 2.6.0+cu124, torchvision 0.21.0+cu124, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), Windows 11 |

**Interruption and resume:** the run was stopped during epoch 3. It was resumed from the epoch-2 checkpoint (`last.pth`
holds model, optimizer, scheduler, AMP scaler, RNG and DataLoader state) into the same run folder. Epoch 3 was redone from
its start, and about 6.7 min of partial epoch-3 work was lost.

**Total training time for 10 epochs: 70.2 min.** That is 14.4 min for epochs 1–2 (sum of their train and validation times in
`training_history.csv`) plus 55.8 min for epochs 3–10 (wall-clock reported in `train_log.txt`). The per-epoch train and
validation times for all 10 epochs alone sum to 69.9 min. The lost ~6.7 min is not counted.

**Per-epoch progress on the `selection` subset (597 images):**

| Epoch | Train loss | mAP@0.5 | mAP@0.75 | mAP@0.5:0.95 | Precision | Recall | Top-box mean IoU | Train time (s) | Best? |
| ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | :----: |
| 1 | 0.9411 | 0.9603 | 0.8042 | 0.6713 | 0.8920 | 0.9548 | 0.8158 | 399.3 | ✓ |
| 2 | 0.9042 | 0.9873 | 0.8342 | 0.7019 | 0.9671 | 0.9832 | 0.8440 | 425.5 | ✓ |
| 3 | 0.8673 | 0.9869 | 0.8316 | 0.6946 | 0.9545 | 0.9849 | 0.8438 | 363.6 | |
| 4 | 0.8094 | 0.9891 | 0.9145 | 0.7634 | 0.9817 | 0.9899 | 0.8741 | 456.2 | ✓ |
| 5 | 0.7326 | 0.9889 | 0.8948 | 0.7765 | 0.9719 | 0.9866 | 0.8764 | 461.4 | ✓ |
| 6 | 0.6483 | 0.9896 | 0.9310 | 0.8032 | 0.9754 | 0.9950 | 0.8896 | 380.1 | ✓ |
| 7 | 0.5510 | 0.9895 | 0.9344 | 0.8079 | 0.9818 | 0.9916 | 0.8964 | 394.6 | ✓ |
| 8 | 0.4565 | 0.9894 | 0.9314 | 0.8285 | 0.9884 | 0.9950 | 0.9061 | 462.4 | ✓ |
| 9 | 0.3776 | 0.9897 | 0.9537 | 0.8508 | 0.9883 | 0.9933 | 0.9158 | 368.3 | ✓ |
| **10** | **0.3202** | **0.9898** | **0.9430** | **0.8551** | **0.9900** | **0.9950** | **0.9168** | 316.2 | ✓ **final** |

Precision and recall are at score ≥ 0.5 and IoU ≥ 0.5. mAP@0.5 plateaued by epoch 4; later epochs mainly tightened the boxes.
The best epoch is the last one and was still improving slightly (+0.004), so a longer schedule might add a little.
Curves: `training_curves.png`.

**Inference latency:**
* **Batched model time:** the evaluation scripts report GPU forward time per image in batches of 4: `11.8 ms/image` on `test`, and 11.3–19.6 ms across runs, depending on GPU state.
* **Single-image call:** one `detect_bird()` call (tensor conversion, transfer to GPU and forward; image already in memory) measured on 100 test images: mean `55.2 ms`, **median `50.3 ms`**, 95th percentile `76.2 ms`.
* **Use the single-image figure** for the integrated pipeline, which processes one image at a time.

## 6. Evaluation Results

All rows use `best.pth` (epoch 10) and the same metric code as training. "IoU ≥ 0.5" means the top box overlaps the ground truth by at least 0.5.

| Set | Images | mAP@0.5 | mAP@0.75 | mAP@0.5:0.95 | Precision | Recall | F1 | Top box IoU ≥ 0.5 | Top-box mean IoU |
| ----- | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| **`test` (official)** | 620 | **0.9988** | **0.9485** | **0.8493** | **0.9920** | **0.9968** | **0.9944** | **0.9935** | **0.9111** |
| `calibration` | 613 | 0.9901 | 0.9544 | 0.8483 | 0.9935 | 0.9967 | 0.9951 | 0.9951 | 0.9140 |
| `selection` (epoch 10) | 597 | 0.9898 | 0.9430 | 0.8551 | 0.9900 | 0.9950 | 0.9925 | 0.9933 | 0.9168 |
| `novel_species` (39 unseen species, report only) | 2,293 | 0.9896 | 0.9434 | 0.8437 | 0.9853 | 0.9922 | 0.9887 | 0.9913 | 0.9118 |
| `train_sample` (seen in training) | 600 | 0.9900 | 0.9899 | 0.9175 | 0.9983 | 0.9983 | 0.9983 | 0.9983 | 0.9454 |
| *Old baseline on `test` (reference only)* | 620 | 0.9838 | 0.8603 | 0.7344 | 0.9254 | 0.9806 | 0.9522 | 0.9710 | 0.8560 |

No image in any set had zero detections. Rough 95% margins on `test`: ±0.6 points for top box IoU ≥ 0.5, ±0.5 for recall.

* **No selection bias:** `test`, `calibration` and `selection` agree within 0.007 mAP@0.5:0.95.
* **Generalizes to unseen species:** `novel_species` is almost as good as `test` (0.8437 vs 0.8493), so the detector works on bird species it never saw.
* **Crops on training images are tighter:** `train_sample` mean IoU 0.9454 vs 0.9111–0.9118 on unseen images, a gap of about **0.034** (Section 8).
* **The old baseline is not a like-for-like comparison.** It was trained for 3 epochs on the original 9,142-image split and selected on the original Part C val. It never trained on the 620 test images, and its best epoch was its last, so selection did not depend on them. It is shown only as a reference: the final detector is +0.115 mAP@0.5:0.95 and +0.055 mean IoU better on the same images.

## 7. Crop Threshold & Single-Image Inference

**Rule:** `crop_detected_bird()` crops the top box (padded by 5% per side, clipped to the image) when its score is ≥ the
crop threshold. Otherwise, or when nothing is detected, it returns the full image. The threshold was chosen once on the
613 `calibration` images: over the grid 0.00–0.95, pick the value that maximizes the mean IoU between the region actually
used (box or full image) and the ground-truth bird, with ties going to the lowest value.

**Why it is `0.0`:** every top box on the calibration images scored at least 0.85, so all thresholds from **0.00 to 0.85
gave identical results** (mean IoU 0.9140). 0.90 and 0.95 were slightly worse (0.9132, 0.9104) because they would have
discarded good boxes. The tie-break picked 0.00. In practice the pipeline always crops the detector's top box. A
full-image fallback happens only when there is no detection at all, which happened on no image in any subset.

**Low-confidence cases on unseen species (~0.1%):** on `novel_species`, the top-box score has median 0.9999 and
1st percentile 0.9817.
* 2 of 2,293 images score below 0.5, 4 below 0.85 and 7 below 0.9; the minimum is 0.2935.
* The two lowest are a Ruby-throated Hummingbird (0.29, IoU 0.48) and a White-throated Sparrow (0.39, IoU 0.80).

These are still cropped to their top box. The threshold was **not** changed after seeing these results: changing it on
report-only data would be leakage.

**Process one image at a time:** `make_crops.py` and the inference API run the detector one image at a time. In batches,
Faster R-CNN pads images to a common size, which shifts scores slightly. The same hummingbird image scores 0.2935 in the
batch-of-4 evaluation and 0.1154 alone. Averages are unaffected (mean IoU 0.9118 vs 0.9110). Processing one image at a
time gives results that do not depend on which other images share the batch. It also matches exactly how the test scripts
will run the detector, so Part D-a trains on the same kind of crops it will see at test time.

## 8. Part D-a Crop Generation Summary

* **Command:** `python -m src.part_c_detection.make_crops --checkpoint outputs/part_c/runs/20261210-033950_da-safe-e10/checkpoints/best.pth` (frozen threshold 0.0)
* **Output:** `outputs/part_c/runs/20261210-033950_da-safe-e10/fewshot_crops/`, containing `train/<species>/*.jpg`, `val/<species>/*.jpg` and `detected_crops.csv`
* **Counts:** **9,138 train** crops (156 species) and **2,293 val** crops (39 species), 11,431 in total. The CSV matches the Part D-a split files exactly: no duplicates, every crop file exists.
* **Time:** **8.7 min** (about 46 ms per image, including reading and saving).
* **Fallbacks / failures:** **0** with no detection and **0** full-image fallbacks. 5 crops come from a top box scoring below 0.5 (3 train, 2 val). 29 crops have IoU < 0.5 with the ground truth (11 train, 18 val).

**Crop quality (mean IoU with the ground-truth box):**

| Crops | Count | Mean IoU | IoU ≥ 0.5 |
| ----- | ----: | ----: | ----: |
| D-a train, all | 9,138 | **0.939** | 0.9988 |
| D-a train, seen by the detector | 7,308 | 0.945 | |
| D-a train, not seen by the detector | 1,830 | 0.914 | |
| D-a val | 2,293 | **0.911** | 0.9922 |

* **Leakage check:** **0** validation rows marked as seen by the detector, **0** validation images in the detector's training set, **0** validation species in the detector's training set. 7,308 / 1,830 training rows are marked seen / unseen, as expected.
* **Train/val crop gap:** about **0.034** mean IoU (detector-seen train crops 0.945 vs val 0.911; `train_sample` 0.9454 vs `novel_species` 0.9118). The external audit rounded this to 0.033. It is below the 0.05 level where out-of-fold detection would be worth its cost, so the plan is **random crop jitter (scale and shift) when training Part D-a**.
* **External audit (Antigravity):** reviewed `detected_crops.csv` and visually inspected 15 train, val and edge-case crops. All 4 checks passed: RGB fidelity, framing/coordinates, no corrupt, empty or distorted images, and species-label consistency.

## 9. Recommended Report Figures & Error Analysis

All figures below come from the final detector:
* **Green** = predicted box with its score ("bird 1.00").
* **Red** = ground truth, tagged "GT".
* **Footer strip:** run ID, subset, image index and IoU.

| Figure | Path | Caption suggestion |
| ----- | ----- | ----- |
| 1 | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/samples_test/20261210-033950_da-safe-e10_eval_val0322_Laysan_Albatross_iou0.99.png` | Test set: Laysan Albatross in flight, IoU 0.99 |
| 2 | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/samples_test/20261210-033950_da-safe-e10_eval_val0107_Brown_Pelican_iou0.96.png` | Test set: Brown Pelican, IoU 0.96 |
| 3 | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/samples_novel_species/20261210-033950_da-safe-e10_eval_val0298_Blue_winged_Warbler_iou0.99.png` | Unseen species: Blue-winged Warbler, IoU 0.99 |
| 4 | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/samples_novel_species/20261210-033950_da-safe-e10_eval_val1793_Ruby_throated_Hummingbird_iou0.96.png` | Unseen species: Ruby-throated Hummingbird next to a feeder, IoU 0.96 |
| Error example (optional) | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/samples_novel_species/20261210-033950_da-safe-e10_eval_val2192_White_throated_Sparrow_iou0.64.png` | Unseen species: White-throated Sparrow in dense branches. The prediction covers the body but cuts off the tail that the ground-truth box includes (IoU 0.64). |

Figures 1–4 were chosen from the generated samples for clean backgrounds and variety (two test, two unseen-species
images). If the audit's own list of four differs, use that list; the same caption rules apply.

**Caption note:** the footer and file names read `val #NNN` / `valNNNN` on every subset (including `test` and
`novel_species`). This is only the image's index within that subset, not a sign that it is a validation image. Name the
subset from the folder (`samples_test`, `samples_novel_species`) in captions.

Other figures: `training_curves.png` (losses, mAP, IoU per epoch) and `val_samples/epoch_10/` (12 selection-set images from the final epoch).

## 10. Known Limitations

1. **Low-confidence detections on unseen species (~0.1%):** 2 of 2,293 `novel_species` images have a top score below 0.5. They are still cropped (threshold 0.0) because calibration had no low-score cases to justify a fallback.
2. **Hard cases:** 0.87% of `novel_species` images (20 of 2,293) have a top box with IoU < 0.5. Typical causes are tiny or hovering birds (hummingbirds), heavy occlusion by branches, and unusual poses. On the D-a crops this is 11 train and 18 val crops.
3. **Multiple birds in one photo:** the API returns only the top-scoring box. In photos with several birds of the same species, it can pick a different bird than the annotated one. The crop still shows the right species, but the IoU with the ground truth is low. (Observed in the external audit.)
4. **`val #...` footer label:** cosmetic only (Section 9).
5. **Line endings and manifest hashes across operating systems:** the repository uses `core.autocrlf=true` on Windows. The split CSVs are byte-identical on Windows checkouts, but on macOS or Linux they may have different line endings. Their SHA-256 values then differ from those in `config.json`, so `train.py --resume` would refuse to continue. `check_protocol()` (counts and disjointness) is not affected.
6. **No held-out Part D-a test species:** D-a validation crops come from a detector that never saw them, but Part D-a's own numbers will still be validation numbers.
7. **Validation reuse across parts:** the Part B segmentation model was trained on the 1,834 Part D-a validation images that sit in the shared master train split. That affects D-b, not this detector, but matters when comparing D-a and D-b.

## 11. Teammate Handoff & Integration Guide

### Step 1: Get the code and install dependencies

```bash
git fetch origin
git checkout hendy-detection-fewshot
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For GPU support install a CUDA build of PyTorch. This run used `torch 2.6.0+cu124` / `torchvision 0.21.0+cu124`, e.g.
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`. A CPU build works too, just slower.

### Step 2: Download the 3 run artifacts and place them at these exact paths

Google Drive: **(https://drive.google.com/drive/folders/1x20AvJwPixzI1ICYGdnDPpVaosLfThN-?usp=drive_link)**

| File | Size | Place at (relative to `CV_Proj/`) |
| ----- | ----: | ----- |
| `best.pth` | 151.8 MB | `outputs/part_c/runs/20261210-033950_da-safe-e10/checkpoints/best.pth` |
| `crop_threshold.json` | 4.6 KB | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/crop_threshold.json` |
| `config.json` | 2.4 KB | `outputs/part_c/runs/20261210-033950_da-safe-e10/config.json` |

* **Exact paths matter.** `inference.DEFAULT_CKPT` points to `best.pth`, and `load_detector()` finds the threshold at `<run folder>/eval/best/crop_threshold.json`.
* **Without the threshold file**, cropping still works (it falls back to accepting any detection, the same as 0.0) but prints a warning on every call.
* **Without `config.json`**, `evaluate.py` and `make_crops.py` don't recognize the run folder.
* **The Part D-a crops (370 MB) don't need downloading:** regenerate them in about 9 minutes with the `make_crops` command in Section 8.

### Step 3: Use the inference API (e.g. in `scripts/integrated_test_pipeline.py`)

```python
from src.part_c_detection.inference import load_detector, crop_detected_bird, draw_detection

# Load once at startup: final da_safe detector, eval mode, frozen crop threshold (0.0)
det_model, device = load_detector()

def run_bird_detection(image_path, vis_path):
    # One call does detection + cropping (image: file path, PIL.Image or RGB NumPy array)
    crop, det = crop_detected_bird(det_model, image_path, device)
    # det = {"box": [x1, y1, x2, y2], "score": float, "found": bool, "weak": bool,
    #        "accepted": bool, "crop_box": [x1, y1, x2, y2]}   (original-image pixels)

    draw_detection(image_path, det).save(vis_path)   # required detection visualization (green box + score)
    return crop, det                                   # crop (PIL RGB) -> Part D-a few-shot model
```

**Return-value contract:**
* **`crop`** (`PIL.Image`, RGB): the bird region (top box + 5% padding, clipped to the image), or the full image if `accepted` is `False`. **Pass this to the Part D-a model.** Part D-a was trained on crops made exactly this way.
* **`det["box"]` / `det["score"]`**: top detection in original-image pixels. `found=False` means nothing was detected (then `box` is the full image and `score` is 0).
* **`det["accepted"]`**: whether the box was used for the crop. `det["crop_box"]` is the region actually returned.
* **`det["weak"]`**: informational only (score < 0.5). It is **not** the crop threshold.
* **Call `crop_detected_bird` once per image** and draw from its `det`, rather than calling `detect_bird()` separately: that would run the model twice.

### Step 4: 5-second verification check

From `CV_Proj/`, after placing the files:

```bash
python -c "from src.part_c_detection.inference import load_detector, crop_detected_bird; from PIL import Image; m, d = load_detector(); c, det = crop_detected_bird(m, Image.new('RGB', (300, 200)), d); print('OK ->', m.training, m.crop_score_thr, c.size, det['found'], d)"
```

Expected output: `OK -> False 0.0 (300, 200) False cuda` (or `cpu`). A blank image has no bird, so the full image comes back.
If `crop_score_thr` prints `None`, `crop_threshold.json` is not at the expected path.

## 12. Critical Contracts & Gotchas (Do Not Break)

1. **Use the final run's checkpoint.** `checkpoints/part_c_detector_best.pth` is the old baseline, kept for comparison only (`inference.BASELINE_CKPT`). `make_crops.py` refuses it.
2. **Never re-run calibration, `test` or `novel_species` evaluation for this checkpoint.** The files are write-once by design: the reported numbers must come from untouched data.
3. **Do not edit the split CSVs** in `splits/part_d_a_safe_detector/` or the Part C / Part D-a manifests. `check_protocol()` fails on any change in counts or overlap.
4. **Process one image at a time** (`crop_detected_bird` per image) so test-time crops match the training crops.
5. **Retraining:** `python -m src.part_c_detection.train --epochs 10 --batch-size 4 --lr 0.01 --seed 42 --workers 0 --run-name <name>` creates a new run folder (about 70 min on an RTX 3050). Then run `evaluate --split calibration`, then `--split test`, on the new `best.pth`. Keep `--workers 0` on Windows.
