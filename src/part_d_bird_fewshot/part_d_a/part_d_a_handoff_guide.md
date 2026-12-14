# Part D-a: Few-Shot Bird Recognition from Scratch — Developer Handoff

## 1. Current Status

**Status:** Complete, evaluated once on `val_official`, ready for pipeline integration

**Model:** ResNet-18 encoder trained **from scratch** (`weights=None`, 0 pretrained weights loaded) → L2-normalised 512-d embedding of a 224 × 224 detected bird crop. Birds are matched by cosine similarity.

**Training:** Stage 1 cosine classifier on 130 `train_base` species (100 epochs), then Stage 2 prototypical episodes (5-way 5-shot, 20 epochs). Total 158 min on an RTX 3050 Laptop GPU (4 GB).

**Final checkpoint:** `stage2_best.pth` (Stage 2, epoch 16) | **Frozen "no match" threshold:** `0.355` (cosine similarity)

| Split (species never trained on) | 5-way 1-shot | 5-way 5-shot | Open-set precision | Recall | F1 | Accuracy |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| `val_internal` (26 species, used for selection + threshold) | 0.797 ± 0.006 | 0.915 ± 0.003 | 0.697 | 0.603 | 0.647 | 0.709 |
| **`val_official`** (39 species, evaluated once) | **0.785 ± 0.006** | **0.906 ± 0.004** | **0.636** | **0.613** | **0.624** | **0.680** |

Few-shot: 1,000 episodes, 15 queries per species, ±95% CI. Open-set: 2,000 balanced anchor episodes (half match, half non-match), 5 candidates each, frozen threshold 0.355.

**Encoder latency:** about 3–7 ms per image (RTX 3050, varies with GPU clocks), excluding image loading and the Part C detector.

## 2. Repository & Artifact Locations

| Asset | Path | Tracked in Git? | Notes |
| ----- | ----- | ----- | ----- |
| **Module code** | `src/part_d_bird_fewshot/part_d_a/` | Yes | `protocol.py`, `model.py`, `data.py`, `metrics.py`, `common.py`, `train.py`, `evaluate.py`, `inference.py` |
| **D-a weights** | `outputs/part_d_a/runs/20261213-231635_scratch-r18/checkpoints/stage2_best.pth` | **No** (89.6 MB) | Download (Section 3) and place at this exact path |
| **D-a frozen threshold** | `outputs/part_d_a/runs/20261213-231635_scratch-r18/eval/stage2_best/no_match_threshold.json` | **No** | Optional: `load_encoder()` falls back to the recorded `0.355` if missing, and errors if the file ever disagrees |
| **Part C detector weights** | `outputs/part_c/runs/20261210-033950_da-safe-e10/checkpoints/best.pth` | **No** (151.8 MB) | Needed to crop raw photos (see `part_c_detection/part_c_handoff_guide.md`) |
| **Part C crop threshold** | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/crop_threshold.json` | **No** | Read automatically by `load_detector()` |
| **Run outputs** | `outputs/part_d_a/runs/20261213-231635_scratch-r18/` | No | `config.json`, `train_log.txt`, `console_output.log`, `history_stage{1,2}.csv`, `curves_stage{1,2}.png`, `eval/stage2_best/*.json` |
| **Data splits** | `splits/part_d_bird_fewshot_{train,val}.csv` | Yes | Shared manifests; D-a never modifies them |

`outputs/` and `*.pth` are gitignored, so the weights travel separately.

## 3. Quick Integration Guide (Individual Test Script & Integrated Pipeline)

### Step 1: Download & place the checkpoints

Google Drive: **https://drive.google.com/drive/folders/1x20AvJwPixzI1ICYGdnDPpVaosLfThN-?usp=drive_link**

| File | Size | SHA-256 | Place at (relative to `CV_Proj/`) |
| ----- | ----- | ----- | ----- |
| `stage2_best.pth` | 89.6 MB | `0a64b556117e5031f748c69d5957c891906a11568d77b6886f3302a6bf4bf0ae` | `outputs/part_d_a/runs/20261213-231635_scratch-r18/checkpoints/stage2_best.pth` |
| `no_match_threshold.json` | 54 KB | `cf5a23774de99b4ae20aea335d66b2150e25618bed20e8320931c25e9aa010b1` | `outputs/part_d_a/runs/20261213-231635_scratch-r18/eval/stage2_best/no_match_threshold.json` |
| `best.pth` (Part C) | 151.8 MB | `9157020978d6fc28dd31feefff038041463cc43affcb834416032f0c6706c58c` | `outputs/part_c/runs/20261210-033950_da-safe-e10/checkpoints/best.pth` |
| `crop_threshold.json` (Part C) | 4.6 KB | `1da3427bde1b03bb9b740d207a84f8a9667460fa8c7def1dd0813998518db4e8` | `outputs/part_c/runs/20261210-033950_da-safe-e10/eval/best/crop_threshold.json` |

Exact paths matter: `inference.DEFAULT_CKPT` and Part C's `DEFAULT_CKPT` point to them, and both thresholds are found next to their checkpoint.

### Step 2: Load both models once

```python
from src.part_c_detection.inference import load_detector
from src.part_d_bird_fewshot.part_d_a.inference import load_encoder, match_anchor, build_prototypes, classify, NO_MATCH

detector, det_device = load_detector()   # Part C, frozen crop threshold 0.0
encoder, device = load_encoder()         # Part D-a stage2_best.pth, encoder.no_match_thr == 0.355
```

Images can be file paths, `PIL.Image`s or RGB NumPy arrays.

### Step 3a: Individual Test Script — anchor vs. N unseen candidates

```python
out = match_anchor(
    encoder, "anchor.jpg", ["cand_0.jpg", "cand_1.jpg", "cand_2.jpg"], device,
    detector=detector, det_device=det_device,          # crop raw photos exactly like training
    candidate_labels=["Species_A", "Species_B", "Species_C"],  # optional; default "0", "1", ...
)
print(out["result"])            # "Species_B"  or  "no match"
print(out["best_similarity"])   # cosine similarity of the closest candidate
```

`thr="frozen"` (default) uses 0.355; pass `thr=None` to always return the closest candidate.

### Step 3b: Integrated Pipeline — detected bird vs. support prototypes

```python
labels, protos = build_prototypes(
    encoder, {"Species_A": ["a1.jpg", "a2.jpg"], "Species_B": ["b1.jpg"]}, device,
    detector=detector, det_device=det_device,
)
res = classify(encoder, "query.jpg", labels, protos, device, detector=detector, det_device=det_device)
print(res["label"], res["similarity"], res["top_k"])
```

If Part C has already cropped the bird (e.g. `crop, det = crop_detected_bird(detector, img, det_device)`), pass the crop with `detector=None` so it is not cropped twice. `save_gallery()` / `load_gallery()` store prototypes so the support set is embedded only once.

### Return values contract

* **`match_anchor` → dict:** `result` (label or `"no match"`), `best_index` (int or `None` when no match), `best_candidate`, `best_similarity`, `similarities` (one per candidate), `threshold`, `anchor_detection`, `candidate_detections` (Part C dicts with `box`, `score`, `found`, `weak`, `accepted`, `crop_box`; `None` when `detector=None`).
* **`build_prototypes` → `(labels, protos)`:** `protos` is a `(L, 512)` unit-length tensor on the CPU.
* **`classify` → dict:** `label`, `similarity`, `top_k` (list of `(label, similarity)`), `detection`.

Invalid input raises a clear error: empty `candidates`, a single image instead of a list, `candidate_labels` of the wrong length, empty `support` or a support class with no images, labels/prototypes count mismatch.

## 4. 5-Second Verification Check

After placing the files, run from `CV_Proj/`:

```bash
python -c "from src.part_d_bird_fewshot.part_d_a.inference import load_encoder; e, d = load_encoder(); print('OK ->', e.run_id, 'stage', e.stage, 'epoch', e.epoch, 'thr', e.no_match_thr, d)"
```

Expected output: `OK -> 20261213-231635_scratch-r18 stage 2 epoch 16 thr 0.355 cuda` (or `cpu`).

## 5. Critical Contracts & Gotchas (Do Not Break)

1. **Always crop raw photos with Part C.** The encoder was trained only on Part C crops (`pad_to_square` → 224 × 224 → ImageNet mean/std, the same `eval_transform()` as validation). Feeding full photos without `detector=...` lowers accuracy.
2. **The threshold is frozen.** `0.355` was calibrated on `val_internal` single-image anchor episodes and must not be re-tuned on `val_official` or test images. `classify()` applies no threshold by default, because averaged prototypes score differently from single images; pass `thr=` only if you calibrate one for prototypes on non-test data.
3. **Import path:** the package is `src.part_d_bird_fewshot.part_d_a` (Part D-b lives next to it in `src.part_d_bird_fewshot.part_d_b`).
4. **Evaluation is one-time.** `evaluate.py` writes `val_internal_metrics.json`, `no_match_threshold.json` and `val_official_metrics.json` once and refuses to overwrite them; `--split val_official` refuses to run before the threshold is frozen.
5. **Retraining** (optional, about 2.5 h on an RTX 3050; keep `--workers 0` on Windows):
   `python -u -m src.part_d_bird_fewshot.part_d_a.train --run-name <name> --s2-epochs 20 --s2-episodes 200`
   then `python -m src.part_d_bird_fewshot.part_d_a.evaluate --split val_internal --checkpoint <run>/checkpoints/stage2_best.pth`, and only then `--split val_official`. Retraining needs the Part C crops in `outputs/part_c/runs/20261210-033950_da-safe-e10/fewshot_crops/`; `protocol.py` checks their SHA-256 and the 130 / 26 / 39 species split before any training.

## 6. Known Limitations / Edge Cases

* **Single-image open set is the hard case:** with one anchor and one image per candidate, F1 is 0.62 on `val_official`; the model is much stronger when several support images are averaged (5-shot 0.906).
* **Threshold drift on new species:** on `val_official` it rejected slightly less often than on `val_internal` (51.8% vs 56.8% "no match"), so false matches rose (254 of 1,000 non-match episodes).
* **No detection:** if Part C finds no bird, the whole image is used (`found=False`, `accepted=False` in the detection dict; without `crop_threshold.json` Part C warns and accepts any detection). Results on such images are less reliable.
