# author: ahmed | stage: part_d_b | model: resnet18_arcface_proto
import argparse
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler, Subset

from src.data.config import project_root, seed as default_seed, splits_dir
from src.data.datasets import FineGrainedDataset
from src.part_d_bird_fewshot.part_d_b.metrics import (
    build_val_prototype_predictions,
    calibrate_no_match_threshold,
    episodic_accuracy,
    sample_open_set_episodes,
)
from src.part_d_bird_fewshot.part_d_b.model import (
    arcface_head,
    bird_embedding_net,
    compute_prototypes,
    proto_scale,
    prototype_logits,
)


def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class episode_batch_sampler(Sampler):
    def __init__(self, labels, n_way=5, k_shot=5, q_query=5, n_episodes=150, seed=42):
        self.by_class = {
            c: np.flatnonzero(labels == c)
            for c in np.unique(labels)
            if np.sum(labels == c) >= k_shot + q_query
        }
        self.classes = np.array(sorted(self.by_class.keys()))
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.n_episodes = n_episodes
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        for _ in range(self.n_episodes):
            chosen = self.rng.choice(self.classes, self.n_way, replace=False)
            picks = [
                self.rng.choice(self.by_class[c], self.k_shot + self.q_query, replace=False)
                for c in chosen
            ]
            support = [int(i) for p in picks for i in p[: self.k_shot]]
            query = [int(i) for p in picks for i in p[self.k_shot :]]
            yield support + query


def train_arcface_epoch(model, head, loader, criterion, optimizer, scaler, device, max_batches=None):
    model.train()
    head.train()
    use_amp = device.type == "cuda"
    total_loss = 0.0
    correct = 0
    seen = 0

    for step, (images, labels) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            emb = model(images)
            logits = head(emb, labels)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        total_loss += loss.item() * bs
        with torch.no_grad():
            eval_logits = head(emb.detach())
            correct += int((eval_logits.argmax(dim=1) == labels).sum().item())
        seen += bs

    avg_loss = total_loss / max(1, seen)
    acc = 100.0 * correct / max(1, seen)
    return avg_loss, acc


def train_proto_epoch(
    model,
    scale_mod,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    n_way,
    k_shot,
    q_query,
    max_batches=None,
):
    model.train()
    scale_mod.train()
    use_amp = device.type == "cuda"
    total_loss = 0.0
    correct = 0
    seen = 0
    n_sup = n_way * k_shot
    sup_labels = torch.arange(n_way, device=device).repeat_interleave(k_shot)
    qry_labels = torch.arange(n_way, device=device).repeat_interleave(q_query)

    for step, (images, _) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        images = images.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            emb = model(images)
            sup_emb = emb[:n_sup]
            qry_emb = emb[n_sup:]
            protos = compute_prototypes(sup_emb, sup_labels, n_way)
            logits = prototype_logits(qry_emb, protos, scale=scale_mod())
            loss = criterion(logits, qry_labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = qry_labels.size(0)
        total_loss += loss.item() * bs
        correct += int((logits.argmax(dim=1) == qry_labels).sum().item())
        seen += bs

    avg_loss = total_loss / max(1, seen)
    acc = 100.0 * correct / max(1, seen)
    return avg_loss, acc


@torch.no_grad()
def extract_val_embeddings(model, loader, device, max_batches=None):
    model.eval()
    use_amp = device.type == "cuda"
    embs = []
    labels = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step, (images, y) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            e = model(images)
        embs.append(e.float().cpu())
        labels.append(y.cpu())

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t0
    return torch.cat(embs, dim=0), torch.cat(labels, dim=0), infer_sec


def evaluate_embeddings(emb, labels, eval_episodes=600, open_set_episodes=2000, seed=42):
    n_way = min(5, int(len(torch.unique(labels))))
    counts = np.bincount(labels.numpy())
    min_count = int(counts[counts > 0].min())
    q_query = max(1, min(10, min_count - 5))
    k5 = min(5, max(1, min_count - 1))

    ep_1shot = episodic_accuracy(
        emb, labels.numpy(), n_way=n_way, k_shot=1, q_query=max(1, min(10, min_count - 1)),
        n_episodes=eval_episodes, seed=seed,
    )
    ep_5shot = episodic_accuracy(
        emb, labels.numpy(), n_way=n_way, k_shot=k5, q_query=q_query,
        n_episodes=eval_episodes, seed=seed + 1,
    )

    n_cand = min(5, max(2, int(len(torch.unique(labels))) - 1))
    open_ep = sample_open_set_episodes(
        emb, labels.numpy(), n_candidates=n_cand, n_episodes=open_set_episodes, seed=seed + 2
    )
    thr, open_scores = calibrate_no_match_threshold(open_ep)

    return {
        "val_1shot_acc": round(ep_1shot["acc"], 4),
        "val_1shot_ci95": round(ep_1shot["ci95"], 4),
        "val_5shot_acc": round(ep_5shot["acc"], 4),
        "val_5shot_ci95": round(ep_5shot["ci95"], 4),
        "no_match_thr": thr,
        "open_set_acc": round(open_scores["accuracy"], 4),
        "open_set_f1": round(open_scores["f1"], 4),
        "open_set_precision": round(open_scores["precision"], 4),
        "open_set_recall": round(open_scores["recall"], 4),
        "closed_set_top1": round(open_scores["closed_set_top1"], 4),
    }


def save_training_curves(history, save_path, title_prefix="Part D-b"):
    steps = list(range(1, len(history) + 1))
    losses = [row["train_loss"] for row in history]
    acc_1 = [row["val_1shot_acc"] * 100.0 for row in history]
    acc_5 = [row["val_5shot_acc"] * 100.0 for row in history]
    open_f1 = [row["open_set_f1"] * 100.0 for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(steps, losses, marker="o", label="train loss")
    axes[0].set_title(f"{title_prefix} Training Loss")
    axes[0].set_xlabel("Epoch (Stage 1 + Stage 2)")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(steps, acc_1, marker="o", label="val 5-way 1-shot (%)")
    axes[1].plot(steps, acc_5, marker="s", label="val 5-way 5-shot (%)")
    axes[1].plot(steps, open_f1, marker="^", label="val open-set f1 (%)")
    axes[1].set_title(f"{title_prefix} Unseen Species Validation Metrics")
    axes[1].set_xlabel("Epoch (Stage 1 + Stage 2)")
    axes[1].set_ylabel("Score (%)")
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="train part d bird few-shot encoder (segmented or cropped)")
    parser.add_argument("--mode", default="segmented", choices=["segmented", "cropped"])
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--epochs", type=int, default=15, help="stage 1 arcface epochs")
    parser.add_argument("--proto-epochs", type=int, default=5, help="stage 2 episodic epochs")
    parser.add_argument("--proto-episodes", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--proto-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--arcface-scale", type=float, default=24.0)
    parser.add_argument("--arcface-margin", type=float, default=0.25)
    parser.add_argument("--eval-episodes", type=int, default=600)
    parser.add_argument("--open-set-episodes", type=int, default=2000)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--seed", type=int, default=default_seed)
    parser.add_argument("--max-batches", type=int, default=None, help="cap batches per epoch for smoke tests")
    parser.add_argument("--max-val-classes", type=int, default=None, help="subset val classes for smoke tests")
    parser.add_argument("--ckpt-path", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = args.mode
    out_subdir = "part_d_a_saif_hendy" if mode == "cropped" else "part_d_b_ahmed"
    title_prefix = "Part D-a (Cropped)" if mode == "cropped" else "Part D-b (Segmented)"
    print(f"using device: {device} | mode: {mode} | arch: {args.arch} | pretrained: {not args.from_scratch}")

    train_csv = splits_dir / "part_d_bird_fewshot_train.csv"
    val_csv = splits_dir / "part_d_bird_fewshot_val.csv"
    ckpt_dir = project_root / "checkpoints"
    out_dir = project_root / "outputs" / out_subdir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    default_ckpt = ckpt_dir / f"part_d_b_ahmed_{args.arch}_{mode}_best.pth"
    ckpt_path = (
        project_root / args.ckpt_path
        if args.ckpt_path and not os.path.isabs(args.ckpt_path)
        else (os.path.abspath(args.ckpt_path) if args.ckpt_path else default_ckpt)
    )

    train_dataset = FineGrainedDataset(train_csv, mode=mode, train=True)
    val_dataset = FineGrainedDataset(val_csv, mode=mode, train=False)

    train_species = set(train_dataset.df["subclass"].unique())
    val_species = set(val_dataset.df["subclass"].unique())
    if train_species & val_species:
        raise RuntimeError("data leakage detected: train and val share bird species")

    total_imgs = len(train_dataset) + len(val_dataset)
    train_pct = 100.0 * len(train_dataset) / max(1, total_imgs)
    val_pct = 100.0 * len(val_dataset) / max(1, total_imgs)
    print(
        f"split: train={len(train_dataset)} ({train_pct:.2f}%, {len(train_species)} species) | "
        f"val={len(val_dataset)} ({val_pct:.2f}%, {len(val_species)} unseen species) | overlap=0"
    )

    val_eval_ds = val_dataset
    val_df_eval = val_dataset.df.reset_index(drop=True)
    if args.max_val_classes is not None:
        keep_classes = sorted(val_dataset.df["subclass"].unique())[: args.max_val_classes]
        keep_idx = val_dataset.df.index[val_dataset.df["subclass"].isin(keep_classes)].tolist()
        val_eval_ds = Subset(val_dataset, keep_idx)
        val_df_eval = val_dataset.df.iloc[keep_idx].reset_index(drop=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    num_train_classes = len(train_dataset.class_to_idx)
    model = bird_embedding_net(
        arch=args.arch,
        embed_dim=args.embed_dim,
        pretrained=not args.from_scratch,
        dropout=args.dropout,
    ).to(device)
    head = arcface_head(
        num_classes=num_train_classes,
        embed_dim=args.embed_dim,
        scale=args.arcface_scale,
        margin=args.arcface_margin,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    backbone_lr = args.lr * 0.2 if not args.from_scratch else args.lr
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": backbone_lr},
            {"params": model.head.parameters(), "lr": args.lr},
            {"params": head.parameters(), "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = []
    best_metric = -1.0
    best_summary = {}
    t_total = time.perf_counter()

    def maybe_save(stage, epoch, metrics, infer_sec):
        nonlocal best_metric, best_summary
        score = metrics["val_5shot_acc"]
        if score <= best_metric:
            return False
        best_metric = score
        best_summary = {
            "stage": stage,
            "epoch": epoch,
            "val_infer_sec": round(infer_sec, 3),
            **metrics,
        }
        torch.save(
            {
                "model_name": f"{args.arch}_bird_fewshot_{mode}",
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "val_acc": round(score * 100.0, 2),
                "val_metric": score,
                "no_match_thr": metrics["no_match_thr"],
                "val_metrics": metrics,
                "config": {
                    "arch": args.arch,
                    "embed_dim": args.embed_dim,
                    "dropout": args.dropout,
                    "pretrained": not args.from_scratch,
                    "mode": mode,
                    "seed": args.seed,
                    "stage": stage,
                    "epoch": epoch,
                },
            },
            ckpt_path,
        )
        return True

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        tr_loss, tr_acc = train_arcface_epoch(
            model, head, train_loader, criterion, optimizer, scaler, device, max_batches=args.max_batches
        )
        scheduler.step()
        val_emb, val_lbl, infer_sec = extract_val_embeddings(model, val_loader, device)
        metrics = evaluate_embeddings(
            val_emb, val_lbl,
            eval_episodes=args.eval_episodes,
            open_set_episodes=args.open_set_episodes,
            seed=args.seed,
        )
        ep_sec = time.perf_counter() - ep_t0
        saved = maybe_save("stage1_arcface", epoch, metrics, infer_sec)

        row = {
            "stage": "stage1_arcface",
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 2),
            "epoch_time_sec": round(ep_sec, 2),
            "val_infer_sec": round(infer_sec, 2),
            **metrics,
        }
        history.append(row)
        tag = " [saved]" if saved else ""
        print(
            f"[S1 {epoch:02d}/{args.epochs}] loss={tr_loss:.4f} tr_acc={tr_acc:.1f}% | "
            f"1-shot={metrics['val_1shot_acc']:.4f} 5-shot={metrics['val_5shot_acc']:.4f} "
            f"open_f1={metrics['open_set_f1']:.4f} thr={metrics['no_match_thr']:.3f} | "
            f"{ep_sec:.1f}s{tag}"
        )

    if args.proto_epochs > 0:
        train_labels_np = np.array(
            [train_dataset.class_to_idx[c] for c in train_dataset.df["subclass"]], dtype=np.int64
        )
        sampler = episode_batch_sampler(
            train_labels_np, n_way=5, k_shot=5, q_query=5, n_episodes=args.proto_episodes, seed=args.seed
        )
        ep_loader = DataLoader(
            train_dataset,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
        scale_mod = proto_scale(init_scale=12.0).to(device)
        proto_opt = torch.optim.AdamW(
            list(model.parameters()) + list(scale_mod.parameters()),
            lr=args.proto_lr,
            weight_decay=args.weight_decay,
        )
        proto_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            proto_opt, T_max=max(1, args.proto_epochs), eta_min=1e-6
        )
        proto_crit = nn.CrossEntropyLoss()

        for epoch in range(1, args.proto_epochs + 1):
            ep_t0 = time.perf_counter()
            tr_loss, tr_acc = train_proto_epoch(
                model, scale_mod, ep_loader, proto_crit, proto_opt, scaler, device,
                n_way=5, k_shot=5, q_query=5, max_batches=args.max_batches,
            )
            proto_sched.step()
            val_emb, val_lbl, infer_sec = extract_val_embeddings(model, val_loader, device)
            metrics = evaluate_embeddings(
                val_emb, val_lbl,
                eval_episodes=args.eval_episodes,
                open_set_episodes=args.open_set_episodes,
                seed=args.seed,
            )
            ep_sec = time.perf_counter() - ep_t0
            saved = maybe_save("stage2_proto", epoch, metrics, infer_sec)

            row = {
                "stage": "stage2_proto",
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 2),
                "epoch_time_sec": round(ep_sec, 2),
                "val_infer_sec": round(infer_sec, 2),
                **metrics,
            }
            history.append(row)
            tag = " [saved]" if saved else ""
            print(
                f"[S2 {epoch:02d}/{args.proto_epochs}] loss={tr_loss:.4f} ep_acc={tr_acc:.1f}% | "
                f"1-shot={metrics['val_1shot_acc']:.4f} 5-shot={metrics['val_5shot_acc']:.4f} "
                f"open_f1={metrics['open_set_f1']:.4f} thr={metrics['no_match_thr']:.3f} | "
                f"{ep_sec:.1f}s{tag}"
            )

    total_train_sec = time.perf_counter() - t_total

    # reload best weights to export consistent validation predictions
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    val_emb, val_lbl, final_infer_sec = extract_val_embeddings(model, val_loader, device)
    idx_to_val_class = {v: k for k, v in val_dataset.class_to_idx.items()}
    pred_rows = build_val_prototype_predictions(
        val_emb, val_lbl.numpy(), idx_to_val_class, k_shot=5, seed=args.seed
    )
    for row in pred_rows:
        row["image_path"] = str(val_df_eval.iloc[row["val_index"]]["image_path"])
    pred_df = pd.DataFrame(pred_rows)[["image_path", "true_label", "pred_label", "confidence"]]
    val_pred_csv = out_dir / f"bird_fewshot_{mode}_val_predictions.csv"
    pred_df.to_csv(val_pred_csv, index=False)

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    save_training_curves(history, out_dir / "training_curves.png", title_prefix=title_prefix)
    ms_per_img = (final_infer_sec / max(1, len(val_emb))) * 1000.0
    summary = {
        "model_name": f"{args.arch}_bird_fewshot_{mode}",
        "mode": mode,
        "checkpoint": str(ckpt_path),
        "val_predictions_csv": str(val_pred_csv),
        "split": {
            "train_images": int(len(train_dataset)),
            "val_images": int(len(val_dataset)),
            "train_pct": round(train_pct, 2),
            "val_pct": round(val_pct, 2),
            "train_species": int(len(train_species)),
            "val_species": int(len(val_species)),
            "species_overlap": 0,
        },
        "total_train_time_sec": round(total_train_sec, 2),
        "val_infer_time_sec": round(final_infer_sec, 3),
        "val_infer_ms_per_image": round(ms_per_img, 2),
        "val_samples": int(len(val_emb)),
        "best": best_summary,
    }
    with open(out_dir / "eval_summary.json", "w") as f_out:
        json.dump(summary, f_out, indent=2)

    print(
        f"done in {total_train_sec:.1f}s | best 5-shot={best_metric:.4f} | "
        f"val infer={final_infer_sec:.2f}s ({ms_per_img:.2f} ms/img)"
    )
    print(f"checkpoint: {ckpt_path}")
    print(f"val predictions: {val_pred_csv}")


if __name__ == "__main__":
    main()
