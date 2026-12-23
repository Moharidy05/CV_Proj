from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.data.config import idx_to_parent, parent_classes, project_root
from src.data.preprocessing import cls_transforms, load_rgb
from src.part_a_classification.model import build_parent_classifier

default_ckpt_path = project_root / "checkpoints" / "part_a_abdelrahman_yasser_efficientnet_b0_best.pth"
_legacy_ckpt_path = project_root / "checkpoints" / "best_parent_classifier.pth"  # name written by train.py

_cached_model = None
_cached_device = None
_val_tf = cls_transforms(train=False)


def load_parent_classifier(checkpoint_path=None, device=None):
    if checkpoint_path is None:
        use_legacy = not default_ckpt_path.is_file() and _legacy_ckpt_path.is_file()
        checkpoint_path = _legacy_ckpt_path if use_legacy else default_ckpt_path
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

    model = build_parent_classifier(num_classes=len(parent_classes), pretrained=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model, device


def _to_pil(image):
    if isinstance(image, (str, Path)):
        return load_rgb(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")


@torch.no_grad()
def predict_parent_class(image, model=None, device=None, checkpoint_path=None, return_probs=False):
    global _cached_model, _cached_device

    if model is None:
        if _cached_model is None:
            _cached_model, _cached_device = load_parent_classifier(checkpoint_path, device)
        model, device = _cached_model, _cached_device
    elif device is None:
        device = next(model.parameters()).device

    pil_img = _to_pil(image)
    tensor = _val_tf(pil_img).unsqueeze(0).to(device)

    logits = model(tensor)
    probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_label = idx_to_parent[pred_idx]

    if return_probs:
        probs_dict = {idx_to_parent[i]: float(probs[i]) for i in range(len(parent_classes))}
        return pred_label, float(probs[pred_idx]), probs_dict
    return pred_label
