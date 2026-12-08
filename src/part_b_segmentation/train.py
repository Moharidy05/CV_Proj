import csv
import time

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.config import project_root, seg_class_map, splits_dir
from src.data.datasets import SegmentationDataset
from src.part_b_segmentation.inference import load_segmentation_model, save_validation_samples
from src.part_b_segmentation.metrics import SegmentationMetrics
from src.part_b_segmentation.model import CombinedSegmentationLoss, ResNet34UNet


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, num_classes=4):
    model.train()
    running_loss = 0.0
    metrics = SegmentationMetrics(num_classes=num_classes)
    use_amp = device.type == "cuda"

    for images, masks in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        metrics.update(logits.detach(), masks)

    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss, metrics.compute()


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes=4):
    model.eval()
    running_loss = 0.0
    metrics = SegmentationMetrics(num_classes=num_classes)
    use_amp = device.type == "cuda"

    for images, masks in tqdm(loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True).long()

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        running_loss += loss.item() * images.size(0)
        metrics.update(logits, masks)

    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss, metrics.compute()


def save_training_curves(history, save_path):
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_miou = [row["train_miou"] for row in history]
    val_miou = [row["val_miou"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, label="Train Loss")
    axes[0].plot(epochs, val_loss, label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, train_miou, label="Train mIoU")
    axes[1].plot(epochs, val_miou, label="Val mIoU")
    axes[1].set_title("Mean IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    num_classes = len(seg_class_map)
    epochs = 15
    batch_size = 16
    num_workers = 0
    encoder_lr = 1e-4
    decoder_lr = 1e-3
    weight_decay = 1e-4

    train_csv = splits_dir / "part_b_segmentation_train.csv"
    val_csv = splits_dir / "part_b_segmentation_val.csv"
    ckpt_dir = project_root / "checkpoints"
    out_dir = project_root / "outputs" / "part_b"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best_segmentation_model.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = SegmentationDataset(train_csv, train=True)
    val_dataset = SegmentationDataset(val_csv, train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    model = ResNet34UNet(num_classes=num_classes, pretrained=True).to(device)

    encoder_params = (
        list(model.enc0.parameters())
        + list(model.enc1.parameters())
        + list(model.enc2.parameters())
        + list(model.enc3.parameters())
        + list(model.enc4.parameters())
    )
    encoder_param_ids = {id(p) for p in encoder_params}
    decoder_params = [p for p in model.parameters() if id(p) not in encoder_param_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": encoder_lr},
            {"params": decoder_params, "lr": decoder_lr},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = CombinedSegmentationLoss(num_classes=num_classes)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_miou = 0.0
    history = []
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, num_classes
        )
        val_loss, val_metrics = validate(model, val_loader, criterion, device, num_classes)
        scheduler.step()
        ep_time = time.perf_counter() - ep_start

        row = {
            "epoch": epoch,
            "time_sec": round(ep_time, 2),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_acc": round(train_metrics["pixel_acc"], 4),
            "val_acc": round(val_metrics["pixel_acc"], 4),
            "train_miou": round(train_metrics["miou"], 4),
            "val_miou": round(val_metrics["miou"], 4),
            "val_mdice": round(val_metrics["mdice"], 4),
            "iou_bg": round(val_metrics["per_class_iou"]["background"], 4),
            "iou_bird": round(val_metrics["per_class_iou"]["bird"], 4),
            "iou_cat": round(val_metrics["per_class_iou"]["cat"], 4),
            "iou_dog": round(val_metrics["per_class_iou"]["dog"], 4),
        }
        history.append(row)

        print(
            f"Epoch [{epoch:02d}/{epochs}] ({ep_time:.1f}s) | "
            f"Train Loss: {train_loss:.4f} mIoU: {train_metrics['miou']:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_metrics['pixel_acc']:.4f} "
            f"mIoU: {val_metrics['miou']:.4f} Dice: {val_metrics['mdice']:.4f} | "
            f"IoU [bg:{row['iou_bg']}, bird:{row['iou_bird']}, cat:{row['iou_cat']}, dog:{row['iou_dog']}]"
        )

        if val_metrics["miou"] > best_miou:
            best_miou = val_metrics["miou"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_miou": best_miou,
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()    

    total_time = time.perf_counter() - total_start
    print(f"\nTraining finished in {total_time / 60:.2f} minutes. Best Val mIoU: {best_miou:.4f}")

    csv_log_path = out_dir / "training_history.csv"
    with open(csv_log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    save_training_curves(history, out_dir / "training_curves.png")

    best_model, device = load_segmentation_model(best_ckpt_path, device=device)
    save_validation_samples(best_model, val_dataset, device, save_dir=out_dir / "samples", num_samples=12)


if __name__ == "__main__":
    main()