# Part B: Multi-Class Semantic Segmentation — Developer Handoff

## 1. Current Status

**Status:** Complete & Ready for Pipeline Integration

**Model:** `ResNet34-UNet` (PyTorch, 4 classes: `background`, `bird`, `cat`, `dog`)

**Best Checkpoint:** Epoch 15 — **Val mIoU: `92.14%`** | **Val Dice: `95.88%`** | **Pixel Acc: `97.80%`**

**Per-Class IoU:** `bg: 97.30%` | `bird: 90.04%` | `cat: 90.19%` | `dog: 91.00%`

**Avg Inference Latency:** `71.46 ms/image` (RTX 4050 Laptop GPU)

## 2. Repository & Artifact Locations

| Asset | Path | Tracked in Git? | Notes |
| ----- | ----- | ----- | ----- |
| **Module Code** | `src/part_b_segmentation/` | Yes | Contains `__init__.py`, `model.py`, `metrics.py`, `train.py`, `inference.py` |
| **Trained Weights** | `checkpoints/best_segmentation_model.pth` | **No** | [Download from Google Drive](https://drive.google.com/file/d/1Ro43FA_5tYYn93jbQ-DLlqIg6TWeH3q0/view?usp=drive_link) and place at this exact path |
| **Data Splits** | `splits/part_b_segmentation_{train,val}.csv` | Yes | Shared master split (`13,811` train / `3,453` val, `seed=42`) |
| **Training Outputs** | `outputs/part_b/` | Optional | `training_history.csv`, `training_curves.png`, and `samples/` (12 val visuals) |
| **Full Documentation** | `documentation/` | Yes | Technical report, curves, terminal logs, and error analysis |

## 3. Quick Integration Guide (For Parts D, E & Unified Pipeline)

You do **not** need to touch `model.py` or preprocessing manually. `inference.py` handles resizing, ImageNet normalization, mask upscaling back to the original image dimensions, and black-background extraction via the shared `src.data.preprocessing.apply_seg_mask`.

### Step 1: Download & Place the Checkpoint

Download `best_segmentation_model.pth` from [Google Drive](https://drive.google.com/file/d/1Ro43FA_5tYYn93jbQ-DLlqIg6TWeH3q0/view?usp=drive_link) and place it at:

```text
CV_Proj/checkpoints/best_segmentation_model.pth
```

### Step 2: Call the Inference API

```python
from src.part_b_segmentation.inference import load_segmentation_model, segment_image

# Load once at startup (auto-detects CUDA/CPU and default checkpoint path)
seg_model, device = load_segmentation_model()

# Run on a single image (accepts file path, PIL.Image, or NumPy RGB array)
pred_mask, foreground_pil, colored_mask_pil = segment_image(
    model=seg_model,
    image=input_image,
    device=device,
    parent_class="cat",  # "bird", "cat", "dog", or None (keeps all foreground classes)
)
```

### Return Values Contract

* **`pred_mask`** (`np.ndarray`, shape `(H, W)`, `uint8`): Pixel-wise class IDs `{0, 1, 2, 3}` resized back to the **original** image `(H, W)` using Nearest-Neighbor interpolation.
* **`foreground_pil`** (`PIL.Image`, RGB): Original animal pixels preserved with background zeroed to black `(0, 0, 0)` — **pass this directly to Part D / Part E fine-grained classifiers**.
* **`colored_mask_pil`** (`PIL.Image`, RGB): Colorized mask (`bg=black`, `bird=red`, `cat=green`, `dog=blue`) ready for saving/visualization.

## 4. 5-Second Verification Check

After placing `best_segmentation_model.pth` in `checkpoints/`, run this from `CV_Proj/` to verify everything works on your machine:

```bash
python -c "from src.part_b_segmentation.inference import load_segmentation_model, segment_image; from PIL import Image; m, d = load_segmentation_model(); mask, fg, col = segment_image(m, Image.new('RGB', (300, 200)), d); print('OK ->', mask.shape, fg.size, d)"
```

Expected output: `OK -> (200, 300) (300, 200) cuda` (or `cpu`).

## 5. Critical Contracts & Gotchas (Do Not Break)

1. **Class ID Mapping (`src/data/config.py`):** Must remain `{"background": 0, "bird": 1, "cat": 2, "dog": 3}`.
2. **Input Resolution (`256 × 256`, Direct Resize):** Unlike Parts A/D/E (which use `pad_to_square`), Part B was trained with direct resize to `256 × 256` (`img_size_seg`). Always use `segment_image()` so inference preprocessing matches training exactly.
3. **Passing `parent_class`:** If Part A already predicted the parent class (`"bird"`, `"cat"`, or `"dog"`), pass it to `segment_image(..., parent_class=pred_parent)` so `apply_seg_mask` isolates only that target class. If omitted (`None`), all non-background pixels (`pred_mask > 0`) are kept.
4. **Dataset Folder Name (If Retraining):** The CSV manifests reference `Birds` (plural). Ensure `data/raw/Birds` exists (not `Bird`).
5. **Retraining on Low-RAM Windows Machines:** `train.py` is currently configured with `num_workers=0`, `pin_memory=False`, and `batch_size=16` to avoid Windows RAM saturation on 8 GB systems. If retraining on a machine with 16+ GB RAM or Linux/Colab, you can safely increase `num_workers=2` or `4` and `pin_memory=True` for faster epochs.

## 6. Known Limitations / Edge Cases

* **Heavy Occlusion:** Dense foreground obstacles (e.g., tree branches crossing over a bird) can cause disconnected body parts like lower tail feathers to be missed.
* **Ultra-Fine Structures:** Very thin features (e.g., wispy crest feathers) may be slightly smoothed out due to the `256 × 256` input resolution.