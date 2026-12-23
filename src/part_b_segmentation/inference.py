import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as tf

from src.data.config import (
    imagenet_mean,
    imagenet_std,
    img_size_seg,
    project_root,
    seg_class_map,
)
from src.data.preprocessing import apply_seg_mask, load_rgb
from src.part_b_segmentation.model import ResNet34UNet


default_ckpt_path = project_root / "checkpoints" / "part_b_yousef_resnet34_unet_best.pth"
_legacy_ckpt_path = project_root / "checkpoints" / "best_segmentation_model.pth"  # name written by train.py

CLASS_COLORS = np.array(
    [
        [0, 0, 0],
        [255, 50, 50],
        [50, 220, 50],
        [50, 120, 255],
    ],
    dtype=np.uint8,
)

MEAN_NP = np.array(imagenet_mean, dtype=np.float32)
STD_NP = np.array(imagenet_std, dtype=np.float32)


def load_segmentation_model(checkpoint_path=None, device=None):
    if checkpoint_path is None:
        use_legacy = not default_ckpt_path.is_file() and _legacy_ckpt_path.is_file()
        checkpoint_path = _legacy_ckpt_path if use_legacy else default_ckpt_path
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet34UNet(num_classes=len(seg_class_map), pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def colorize_mask(mask):
    colored = CLASS_COLORS[np.clip(mask, 0, len(CLASS_COLORS) - 1)]
    return Image.fromarray(colored, mode="RGB")


def _to_pil(image):
    if isinstance(image, (str, Path)):
        return load_rgb(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(image.astype(np.uint8), mode="RGB")


@torch.no_grad()
def segment_image(model, image, device, parent_class=None):
    pil_img = _to_pil(image)
    orig_w, orig_h = pil_img.size

    resized = tf.resize(pil_img, list(img_size_seg), interpolation=tf.InterpolationMode.BILINEAR)
    tensor = tf.normalize(tf.to_tensor(resized), imagenet_mean, imagenet_std)
    tensor = tensor.unsqueeze(0).to(device)

    logits = model(tensor)
    pred_small = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    pred_mask = np.array(
        Image.fromarray(pred_small, mode="L").resize((orig_w, orig_h), resample=Image.NEAREST),
        dtype=np.uint8,
    )

    if parent_class is not None:
        cid = seg_class_map[parent_class.lower()] if isinstance(parent_class, str) else int(parent_class)
        foreground_pil = apply_seg_mask(pil_img, pred_mask, cid)
    else:
        img_np = np.array(pil_img)
        keep = (pred_mask > 0)[..., None]
        foreground_pil = Image.fromarray(np.where(keep, img_np, 0).astype(np.uint8), mode="RGB")

    colored_mask_pil = colorize_mask(pred_mask)
    return pred_mask, foreground_pil, colored_mask_pil


def save_validation_samples(model, dataset, device, save_dir=None, num_samples=12):
    save_path = Path(save_dir) if save_dir else (project_root / "outputs" / "part_b" / "samples")
    save_path.mkdir(parents=True, exist_ok=True)

    indices = np.linspace(0, len(dataset) - 1, min(num_samples, len(dataset)), dtype=int)
    times = []

    for idx in indices:
        img_tensor, gt_mask = dataset[idx]
        inp = img_tensor.unsqueeze(0).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(inp)
            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

        img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
        img_np = np.clip((img_np * STD_NP + MEAN_NP) * 255.0, 0, 255).astype(np.uint8)
        gt_np = gt_mask.cpu().numpy()

        keep = (pred_mask > 0)[..., None]
        fg_np = np.where(keep, img_np, 0).astype(np.uint8)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(img_np)
        axes[0].set_title("Original")
        axes[1].imshow(colorize_mask(gt_np))
        axes[1].set_title("Ground Truth")
        axes[2].imshow(colorize_mask(pred_mask))
        axes[2].set_title("Predicted Mask")
        axes[3].imshow(fg_np)
        axes[3].set_title("Black-BG Foreground")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(save_path / f"val_sample_{idx}.png", dpi=150)
        plt.close(fig)

    avg_ms = (sum(times) / len(times)) * 1000.0
    print(f"Saved {len(indices)} validation samples to {save_path} | Avg inference time: {avg_ms:.2f} ms/image")
    return avg_ms