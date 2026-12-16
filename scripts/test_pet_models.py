import argparse
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
from torchvision import models

from src.data.datasets import FineGrainedDataset


def load_resnet(ckpt, num_classes, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()

    val_csv = root / "splits" / "part_e_pet_recognition_val.csv"
    ckpt_dir = root / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_ck = torch.load(ckpt_dir / "part_e_badr_sabry_resnet18_pet_raw_best.pth", map_location=device, weights_only=False)
    seg_ck = torch.load(ckpt_dir / "part_e_badr_sabry_resnet18_pet_segmented_best.pth", map_location=device, weights_only=False)
    cls_to_idx = raw_ck["class_to_idx"]
    idx_to_cls = {v: k for k, v in cls_to_idx.items()}

    raw_model = load_resnet(raw_ck, len(cls_to_idx), device)
    seg_model = load_resnet(seg_ck, len(cls_to_idx), device)

    raw_ds = FineGrainedDataset(val_csv, mode="raw", train=False, class_to_idx=cls_to_idx)
    seg_ds = FineGrainedDataset(val_csv, mode="segmented", train=False, class_to_idx=cls_to_idx)

    raw_img, label = raw_ds[args.index]
    seg_img, _ = seg_ds[args.index]

    with torch.no_grad():
        raw_pred = raw_model(raw_img.unsqueeze(0).to(device)).argmax(dim=1).item()
        seg_pred = seg_model(seg_img.unsqueeze(0).to(device)).argmax(dim=1).item()

    print(f"device: {device} | sample: {args.index}")
    print(f"actual: {idx_to_cls[label]}")
    print(f"raw pred: {idx_to_cls[raw_pred]}")
    print(f"segmented pred: {idx_to_cls[seg_pred]}")


if __name__ == "__main__":
    main()
