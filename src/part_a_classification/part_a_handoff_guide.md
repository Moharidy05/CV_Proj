# Part A: Stage 1 Parent Classification - Handoff

## 1. Results Summary
- **Model:** EfficientNet-B0 (pretrained ImageNet weights, full fine-tuning on all 4,011,391 parameters)
- **Split:** 80% Train (13,811 images) / 20% Val (3,453 images), `seed=42`
- **Best Checkpoint:** Epoch 8 / 8
- **Val Accuracy:** 99.88% (3449/3453 correct, 4 errors)
- **Val Macro F1:** 99.74%
- **Per-Class Recall:** bird: 99.96% | cat: 99.13% | dog: 100.00%
- **Training Time:** 978.89s (16.31 min on Colab T4 GPU)
- **Validation Time:** 19.59s for 3453 images
- **Avg Inference Latency:** 8.33 ms/image

## 2. Files & Checkpoint Location
- Module code: `src/part_a_classification/` (`model.py`, `train.py`, `inference.py`)
- Checkpoint path: `checkpoints/best_parent_classifier.pth`
- Report artifacts: `outputs/part_a/` (`training_history.csv`, `training_curves.png`, `confusion_matrix.png`, `val_predictions_grid.png`, `misclassified_samples.png`, `eval_metrics.json`)

## 3. Pipeline Integration Usage
Place `best_parent_classifier.pth` inside `checkpoints/`, then call:

```python
from src.part_a_classification.inference import load_parent_classifier, predict_parent_class

# load once at startup
cls_model, device = load_parent_classifier()

# predict on file path, PIL.Image, or RGB numpy array -> returns "bird", "cat", or "dog"
parent_class = predict_parent_class(image_path, model=cls_model, device=device)

# or standalone single-argument call (auto-loads and caches model)
parent_class = predict_parent_class(image_path)
```

## 4. Quick Verification
```bash
python -c "from src.part_a_classification.inference import load_parent_classifier, predict_parent_class; from PIL import Image; m, d = load_parent_classifier(); print('OK ->', predict_parent_class(Image.new('RGB', (224, 224)), m, d), d)"
```
