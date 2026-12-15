import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from src.data.config import (
    idx_to_parent,
    parent_classes,
    project_root,
    raw_data_dir,
    seed,
    splits_dir,
)
from src.data.preprocessing import cls_transforms, load_rgb
from src.part_a_classification.model import build_parent_classifier


def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class ParentClassificationDataset(Dataset):
    def __init__(self, csv_path, train=True):
        self.df = pd.read_csv(csv_path)
        self.tf = cls_transforms(train=train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel_path = str(row["image_path"]).replace("\\", "/")
        img = load_rgb(raw_data_dir / rel_path)
        return self.tf(img), int(row["parent_idx"])


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    use_amp = device.type == "cuda"

    running_loss = 0.0
    all_preds = []
    all_targets = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            running_loss += loss.item() * images.size(0)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    avg_loss = running_loss / len(loader.dataset)
    acc = 100.0 * sum(p == t for p, t in zip(all_preds, all_targets)) / len(all_targets)
    macro_f1 = 100.0 * f1_score(all_targets, all_preds, average="macro")
    return avg_loss, acc, macro_f1


def main():
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    epochs = 8
    batch_size = 64
    num_workers = 0 if os.name == "nt" else 2

    train_csv = splits_dir / "part_a_classification_train.csv"
    val_csv = splits_dir / "part_a_classification_val.csv"
    ckpt_dir = project_root / "checkpoints"
    out_dir = project_root / "outputs" / "part_a"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best_parent_classifier.pth"

    train_dataset = ParentClassificationDataset(train_csv, train=True)
    val_dataset = ParentClassificationDataset(val_csv, train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    counts = train_dataset.df["parent_idx"].value_counts().sort_index().values
    class_weights = counts.sum() / (len(counts) * counts)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model = build_parent_classifier(num_classes=len(parent_classes), pretrained=True)
    for param in model.parameters():
        param.requires_grad = True
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": 1e-4},
            {"params": model.classifier.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = []
    best_val_acc = 0.0
    best_epoch = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler
        )
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        ep_time = time.perf_counter() - ep_start

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 2),
            "train_f1": round(train_f1, 2),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 2),
            "val_f1": round(val_f1, 2),
            "epoch_time_sec": round(ep_time, 2),
        })

        tag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_name": "efficientnet_b0",
                    "model_state_dict": model.state_dict(),
                    "parent_classes": list(parent_classes),
                    "class_to_idx": {name: i for i, name in enumerate(parent_classes)},
                    "idx_to_class": dict(idx_to_parent),
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "epoch": epoch,
                },
                ckpt_path,
            )
            tag = " [saved]"

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% F1: {val_f1:.2f}% | "
            f"Time: {ep_time:.1f}s{tag}"
        )

    total_time = time.perf_counter() - t_start
    print(f"Done in {total_time:.2f}s | Best Val Acc: {best_val_acc:.2f}% (epoch {best_epoch})")

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    with open(out_dir / "training_summary.json", "w") as f:
        json.dump(
            {
                "model_name": "efficientnet_b0",
                "epochs": epochs,
                "best_epoch": best_epoch,
                "best_val_acc": round(best_val_acc, 2),
                "total_train_time_sec": round(total_time, 2),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
