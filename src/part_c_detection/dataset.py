"""Part C dataset: bird images + ground-truth boxes for torchvision detectors.

Boxes stay in ORIGINAL pixel coordinates (x1, y1, x2, y2). Resizing and
normalisation happen inside the Faster R-CNN model (GeneralizedRCNNTransform),
which also maps predicted boxes back to original coordinates.
"""
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as tf
from torchvision.transforms import ColorJitter

from src.data.config import raw_data_dir
from src.data.preprocessing import load_rgb


def to_local_path(rel_path):
    # split CSVs were written on Windows ("Birds\images\..."); this works on any OS
    return raw_data_dir.joinpath(*str(rel_path).replace("\\", "/").split("/"))


def parse_box(bbox_str):
    return [float(v) for v in str(bbox_str).split(",")]


def clip_box(box, w, h):
    """Keep a ground-truth box inside the image and at least 1 px wide/high.
    Used for training targets, metrics and visualisations alike."""
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, min(x1, w - 1)), max(1.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h - 1)), max(1.0, min(y2, h))
    x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
    return [x1, y1, x2, y2]


class BirdDetectionDataset(Dataset):
    def __init__(self, csv_path, train=True, hflip_prob=0.5, max_items=None):
        # csv_path may also be a DataFrame with the split CSV columns (see protocol.load_split)
        df = csv_path.copy() if isinstance(csv_path, pd.DataFrame) else pd.read_csv(csv_path)
        df = df[df["bbox_xyxy"].notna() & (df["bbox_xyxy"] != "")].reset_index(drop=True)
        self.df = df.iloc[:max_items].reset_index(drop=True) if max_items else df
        self.train = train
        self.hflip_prob = hflip_prob
        self.jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_rgb(to_local_path(row["image_path"]))
        w, h = img.size
        x1, y1, x2, y2 = clip_box(parse_box(row["bbox_xyxy"]), w, h)

        if self.train:
            # all augmentation randomness comes from torch's RNG, which train.py seeds
            # (and DataLoader re-seeds per worker), so augmentation is reproducible
            img = self.jitter(img)  # colour only: the box does not move
            if torch.rand(1).item() < self.hflip_prob:
                img = tf.hflip(img)
                x1, x2 = w - x2, w - x1  # a flip mirrors the box too

        target = {
            "boxes": torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),  # 0 = background, 1 = bird
            "image_id": idx,
        }
        return tf.to_tensor(img), target


def detection_collate(batch):
    # images have different sizes, so keep them as lists instead of stacking
    images, targets = zip(*batch)
    return list(images), list(targets)
