from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.config import raw_data_dir, seg_class_map
from src.data.preprocessing import (
    apply_seg_mask,
    cls_transforms,
    crop_bird,
    fewshot_transforms,
    load_mask,
    load_rgb,
    mask_to_multiclass,
    seg_preprocess,
)


class ParentClsDataset(Dataset):
    def __init__(self, csv_path, train=True):
        self.df = pd.read_csv(csv_path)
        self.tf = cls_transforms(train=train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_rgb(raw_data_dir / row["image_path"])
        return self.tf(img), int(row["parent_idx"])


class SegmentationDataset(Dataset):
    def __init__(self, csv_path, train=True):
        self.df = pd.read_csv(csv_path)
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_rgb(raw_data_dir / row["image_path"])
        raw_m = load_mask(raw_data_dir / row["mask_path"])
        mc_mask = mask_to_multiclass(raw_m, row["parent_class"])
        return seg_preprocess(img, mc_mask, train=self.train)


class DetectionDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_rgb(raw_data_dir / row["image_path"])
        box = [float(v) for v in str(row["bbox_xyxy"]).split(",")]
        target = {
            "boxes": torch.tensor([box], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
        }
        return img, target


class FineGrainedDataset(Dataset):
    # mode: "raw", "cropped" (bird bbox), or "segmented" (black background)
    def __init__(self, csv_path, mode="raw", train=True, class_to_idx=None, pred_mask_dir=None):
        self.df = pd.read_csv(csv_path)
        self.mode = mode
        self.pred_mask_dir = Path(pred_mask_dir) if pred_mask_dir is not None else None
        self.tf = fewshot_transforms(train=train)

        classes = sorted(self.df["subclass"].unique())
        self.class_to_idx = class_to_idx or {c: i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel_path = str(row["image_path"]).replace("\\", "/")
        img = load_rgb(raw_data_dir / rel_path)

        if self.mode == "cropped" and pd.notna(row["bbox_xyxy"]) and row["bbox_xyxy"] != "":
            box = [float(v) for v in str(row["bbox_xyxy"]).split(",")]
            img = crop_bird(img, box)
        elif self.mode == "segmented":
            cid = seg_class_map[row["parent_class"]]
            if self.pred_mask_dir is not None:
                pm_path = self.pred_mask_dir / Path(rel_path).with_suffix(".png")
                mc_mask = load_mask(pm_path)
                img = apply_seg_mask(img, mc_mask, cid)
            elif pd.notna(row["mask_path"]) and row["mask_path"] != "":
                raw_m = load_mask(raw_data_dir / row["mask_path"])
                mc_mask = mask_to_multiclass(raw_m, row["parent_class"])
                img = apply_seg_mask(img, mc_mask, cid)

        label = self.class_to_idx[row["subclass"]]
        return self.tf(img), label