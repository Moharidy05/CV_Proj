import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms
from torchvision.transforms import functional as tf

from src.data.config import (
    imagenet_mean,
    imagenet_std,
    img_size_cls,
    img_size_fewshot,
    img_size_seg,
    seg_class_map,
)


def load_rgb(path):
    return Image.open(path).convert("RGB")


def load_mask(path):
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


def pad_to_square(image, fill=0):
    # keeps animal proportions intact instead of stretching beaks, ears, or bodies
    w, h = image.size
    side = max(w, h)
    pad_l = (side - w) // 2
    pad_t = (side - h) // 2
    pad_r = side - w - pad_l
    pad_b = side - h - pad_t
    return ImageOps.expand(image, border=(pad_l, pad_t, pad_r, pad_b), fill=fill)


def mask_to_multiclass(raw_mask, parent_class):
    # supports trimaps (1=fg, 2=bg, 3=border) as well as 0/1 or 0/255 masks
    cid = seg_class_map[parent_class.lower()]
    vals = set(np.unique(raw_mask).tolist())

    if vals.issubset({1, 2, 3}):
        fg = (raw_mask == 1) | (raw_mask == 3)
    else:
        fg = raw_mask > 0

    out = np.zeros_like(raw_mask, dtype=np.uint8)
    out[fg] = cid
    return out


def cls_transforms(train=True, size=img_size_cls, preserve_aspect=True):
    steps = [transforms.Lambda(pad_to_square)] if preserve_aspect else []
    steps.append(transforms.Resize(size))

    if train:
        steps.extend([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.2, 0.2, 0.2),
        ])

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])
    return transforms.Compose(steps)


def fewshot_transforms(train=True, size=img_size_fewshot):
    return cls_transforms(train=train, size=size, preserve_aspect=True)


def seg_preprocess(image, multiclass_mask, size=img_size_seg, train=True):
    mask_pil = Image.fromarray(multiclass_mask, mode="L")

    image = tf.resize(image, list(size), interpolation=tf.InterpolationMode.BILINEAR)
    mask_pil = tf.resize(mask_pil, list(size), interpolation=tf.InterpolationMode.NEAREST)

    if train and torch.rand(1).item() < 0.5:
        image = tf.hflip(image)
        mask_pil = tf.hflip(mask_pil)

    img_t = tf.normalize(tf.to_tensor(image), imagenet_mean, imagenet_std)
    mask_t = torch.from_numpy(np.array(mask_pil, dtype=np.int64))
    return img_t, mask_t


def apply_seg_mask(image, pred_mask, target_class_id):
    # keeps foreground pixels as-is and zeroes everything else (black background)
    img_np = np.array(image.convert("RGB")) if isinstance(image, Image.Image) else image.copy()

    if pred_mask.shape[:2] != img_np.shape[:2]:
        pred_mask = np.array(
            Image.fromarray(pred_mask.astype(np.uint8)).resize(
                (img_np.shape[1], img_np.shape[0]), resample=Image.NEAREST
            )
        )

    keep = (pred_mask == target_class_id)[..., None]
    out = np.where(keep, img_np, 0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def crop_bird(image, bbox_xyxy, pad=0.05):
    img = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image)
    w, h = img.size
    x1, y1, x2, y2 = bbox_xyxy

    px = max(1.0, x2 - x1) * pad
    py = max(1.0, y2 - y1) * pad

    left = max(0, int(round(x1 - px)))
    top = max(0, int(round(y1 - py)))
    right = min(w, int(round(x2 + px)))
    bottom = min(h, int(round(y2 + py)))

    if right <= left or bottom <= top:
        return img
    return img.crop((left, top, right, bottom))