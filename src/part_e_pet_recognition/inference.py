from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as f
from torchvision import models

from src.data.config import project_root
from src.data.preprocessing import fewshot_transforms, load_rgb

_eval_tf = fewshot_transforms(train=False)


def resolve_pet_checkpoint(mode="segmented", checkpoint_path=None):
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        return p if p.is_absolute() else (project_root / p)

    candidates = [
        project_root / "checkpoints" / f"part_e_badr_sabry_resnet18_pet_{mode}_best.pth",
        project_root / "checkpoints" / f"dog_cat_{mode}_best.pth",
        project_root / "checkpoints" / f"pet_cls_{mode}_best.pth",
        project_root / "outputs" / "part_e" / f"dog_cat_{mode}_best.pth",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _to_pil(image):
    if isinstance(image, (str, Path)):
        return load_rgb(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")


def load_pet_classifier(checkpoint_path=None, mode="segmented", device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = resolve_pet_checkpoint(mode=mode, checkpoint_path=checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"part e ({mode}) checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    model.checkpoint_path = str(ckpt_path)
    return model, idx_to_class, device


@torch.no_grad()
def predict_pet_breed(image, model, idx_to_class, device, top_k=3):
    pil_img = _to_pil(image)
    tensor = _eval_tf(pil_img).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = f.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    order = np.argsort(-probs)
    best_idx = int(order[0])
    return {
        "breed": idx_to_class[best_idx],
        "confidence": float(probs[best_idx]),
        "top_k": [(idx_to_class[int(i)], float(probs[int(i)])) for i in order[:top_k]],
    }
