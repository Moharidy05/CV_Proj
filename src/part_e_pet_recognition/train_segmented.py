import argparse
import csv
import json
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as f
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.models import ResNet18_Weights
from torchvision.transforms import functional as tf

from src.data.config import imagenet_mean, imagenet_std, img_size_seg, raw_data_dir
from src.data.datasets import FineGrainedDataset
from src.data.preprocessing import load_rgb
from src.part_b_segmentation.inference import load_segmentation_model


class _RawImageBatch(Dataset):
    def __init__(self, rel_paths):
        self.rel_paths = rel_paths

    def __len__(self):
        return len(self.rel_paths)

    def __getitem__(self, idx):
        rel = self.rel_paths[idx]
        img = load_rgb(raw_data_dir / rel)
        resized = tf.resize(img, list(img_size_seg), interpolation=tf.InterpolationMode.BILINEAR)
        tensor = tf.normalize(tf.to_tensor(resized), imagenet_mean, imagenet_std)
        return tensor, rel


def ensure_pred_masks(csv_paths, pred_mask_dir, part_b_ckpt, device, log):
    pred_mask_dir = Path(pred_mask_dir)
    all_rels = []
    for cp in csv_paths:
        df = pd.read_csv(cp)
        all_rels.extend(str(p).replace("\\", "/") for p in df["image_path"].tolist())

    missing = [r for r in all_rels if not (pred_mask_dir / Path(r).with_suffix(".png")).is_file()]
    if not missing:
        log(f"using cached part b predicted masks in {pred_mask_dir} ({len(all_rels)} images)")
        return 0.0

    log(f"caching part b predicted masks for {len(missing)}/{len(all_rels)} images -> {pred_mask_dir}")
    seg_model, device = load_segmentation_model(part_b_ckpt, device=device)
    ds = _RawImageBatch(missing)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    t0 = time.perf_counter()
    with torch.no_grad():
        for tensors, rels in loader:
            tensors = tensors.to(device, non_blocking=True)
            preds = torch.argmax(seg_model(tensors), dim=1).cpu().numpy().astype(np.uint8)
            for i, rel in enumerate(rels):
                out_p = pred_mask_dir / Path(rel).with_suffix(".png")
                out_p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(preds[i], mode="L").save(out_p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    del seg_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log(f"cached {len(missing)} predicted masks in {sec:.2f}s ({1000.0 * sec / len(missing):.2f} ms/img)")
    return sec


def evaluate_and_export(model, val_ds, val_loader, idx_to_cls, device, pred_csv):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        _ = model(torch.zeros(2, 3, 224, 224, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    val_loss_sum = 0.0
    fwd_sec = 0.0
    rows = []
    img_paths = val_ds.df["image_path"].tolist()
    offset = 0

    t0 = time.perf_counter()
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tf0 = time.perf_counter()
            logits = model(imgs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_sec += time.perf_counter() - tf0

            val_loss_sum += criterion(logits, labels).item() * imgs.size(0)
            probs = f.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            for i in range(imgs.size(0)):
                rows.append({
                    "image_path": img_paths[offset + i],
                    "true_label": idx_to_cls[int(labels[i].item())],
                    "pred_label": idx_to_cls[int(preds[i].item())],
                    "confidence": f"{float(confs[i].item()):.6f}",
                })
            offset += imgs.size(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    eval_sec = time.perf_counter() - t0

    with open(pred_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_path", "true_label", "pred_label", "confidence"])
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    cats = [r for r in rows if str(r["image_path"]).startswith("Cats")]
    dogs = [r for r in rows if str(r["image_path"]).startswith("Dogs")]
    ok_all = sum(1 for r in rows if r["true_label"] == r["pred_label"])
    ok_cat = sum(1 for r in cats if r["true_label"] == r["pred_label"])
    ok_dog = sum(1 for r in dogs if r["true_label"] == r["pred_label"])

    return {
        "num_images": n,
        "val_loss": round(val_loss_sum / n, 4),
        "val_acc_pct": round(100.0 * ok_all / n, 2),
        "correct": ok_all,
        "cat_acc_pct": round(100.0 * ok_cat / len(cats), 2),
        "cat_correct": ok_cat,
        "cat_total": len(cats),
        "dog_acc_pct": round(100.0 * ok_dog / len(dogs), 2),
        "dog_correct": ok_dog,
        "dog_total": len(dogs),
        "total_eval_time_sec": round(eval_sec, 2),
        "ms_per_image_total": round(1000.0 * eval_sec / n, 2),
        "gpu_forward_time_sec": round(fwd_sec, 2),
        "ms_per_image_forward": round(1000.0 * fwd_sec / n, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mask-source", default="predicted", choices=["predicted", "gt"])
    p.add_argument("--pred-mask-dir", default=str(project_root / "outputs" / "part_e_badr_sabry" / "pred_masks"))
    p.add_argument("--part-b-ckpt", default=str(project_root / "checkpoints" / "part_b_yousef_resnet34_unet_best.pth"))
    args = p.parse_args()

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    train_csv = project_root / "splits" / "part_e_pet_recognition_train.csv"
    val_csv = project_root / "splits" / "part_e_pet_recognition_val.csv"
    ckpt_path = project_root / "checkpoints" / "part_e_badr_sabry_resnet18_pet_segmented_best.pth"
    out_dir = project_root / "outputs" / "part_e_badr_sabry"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    batch_size = 16
    epochs = 5
    lr = 1e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"part e (segmented, mask_source={args.mask_source}) | device: {device} ({gpu_name})")

    pred_dir = None
    mask_cache_sec = 0.0
    if args.mask_source == "predicted":
        pred_dir = Path(args.pred_mask_dir)
        mask_cache_sec = ensure_pred_masks([train_csv, val_csv], pred_dir, Path(args.part_b_ckpt), device, log)

    tr_ds = FineGrainedDataset(train_csv, mode="segmented", train=True, pred_mask_dir=pred_dir)
    va_ds = FineGrainedDataset(val_csv, mode="segmented", train=False, class_to_idx=tr_ds.class_to_idx, pred_mask_dir=pred_dir)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    num_classes = len(tr_ds.class_to_idx)
    idx_to_cls = {v: k for k, v in tr_ds.class_to_idx.items()}
    log(f"classes: {num_classes} | train: {len(tr_ds)} | val: {len(va_ds)}")

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    best_acc = 0.0
    best_epoch = 0
    best_train_acc = 0.0
    best_train_loss = 0.0
    t_train_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_ok = 0
        tr_n = 0

        for imgs, labels in tr_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            tr_loss_sum += loss.item() * imgs.size(0)
            tr_ok += (logits.argmax(dim=1) == labels).sum().item()
            tr_n += imgs.size(0)

        tr_loss = tr_loss_sum / tr_n
        tr_acc = 100.0 * tr_ok / tr_n

        model.eval()
        va_loss_sum = 0.0
        va_ok = 0
        va_n = 0
        with torch.no_grad():
            for imgs, labels in va_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(imgs)
                va_loss_sum += criterion(logits, labels).item() * imgs.size(0)
                va_ok += (logits.argmax(dim=1) == labels).sum().item()
                va_n += imgs.size(0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.perf_counter() - ep_t0
        va_loss = va_loss_sum / va_n
        va_acc = 100.0 * va_ok / va_n

        history.append({
            "mode": f"segmented_{args.mask_source}",
            "epoch": ep,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 2),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 2),
            "epoch_time_sec": round(ep_sec, 2),
        })
        log(
            f"ep {ep}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.2f}% | "
            f"val loss {va_loss:.4f} acc {va_acc:.2f}% | {ep_sec:.1f}s"
        )

        if va_acc > best_acc:
            best_acc = va_acc
            best_epoch = ep
            best_train_acc = tr_acc
            best_train_loss = tr_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": tr_ds.class_to_idx,
                    "epoch": ep,
                    "mask_source": args.mask_source,
                    "train_acc": round(tr_acc, 2),
                    "val_acc": round(va_acc, 2),
                },
                ckpt_path,
            )

    total_train_sec = time.perf_counter() - t_train_start

    hist_csv = out_dir / "training_history_segmented.csv"
    with open(hist_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["mode", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time_sec"])
        w.writeheader()
        w.writerows(history)

    best_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])
    eval_res = evaluate_and_export(
        model, va_ds, va_loader, idx_to_cls, device, out_dir / "pet_cls_segmented_val_predictions.csv"
    )

    summary = {
        "mode": "segmented",
        "mask_source": args.mask_source,
        "model": "resnet18",
        "device": str(device),
        "gpu_name": gpu_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_images": len(tr_ds),
        "val_images": len(va_ds),
        "num_classes": num_classes,
        "best_epoch": best_epoch,
        "final_train_loss": history[-1]["train_loss"],
        "final_train_acc_pct": history[-1]["train_acc"],
        "best_epoch_train_loss": round(best_train_loss, 4),
        "best_epoch_train_acc_pct": round(best_train_acc, 2),
        "mask_cache_time_sec": round(mask_cache_sec, 2),
        "total_train_time_sec": round(total_train_sec, 2),
        "total_train_time_min": round(total_train_sec / 60.0, 2),
        "eval": eval_res,
    }
    (out_dir / "eval_summary_segmented.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(
        f"done segmented ({args.mask_source}) | train: {total_train_sec:.2f}s ({total_train_sec / 60:.2f}m) | "
        f"best ep {best_epoch} val acc: {eval_res['val_acc_pct']:.2f}% "
        f"(cat {eval_res['cat_acc_pct']:.2f}%, dog {eval_res['dog_acc_pct']:.2f}%) | "
        f"eval: {eval_res['total_eval_time_sec']:.2f}s ({eval_res['ms_per_image_total']:.2f} ms/img)"
    )
    (out_dir / "train_log_segmented.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
