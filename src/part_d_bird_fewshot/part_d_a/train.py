"""Part D-a training: few-shot bird recognition FROM SCRATCH on Part C detected crops.

    python -m src.part_d_bird_fewshot.part_d_a.train --run-name scratch-r18
    python -m src.part_d_bird_fewshot.part_d_a.train --resume outputs/part_d_a/runs/<run_id>/checkpoints/stage1_last.pth

Stage 1  representation learning: ResNet-18 (weights=None) + cosine classifier (optionally
         ArcFace margin) over the 130 train_base species, strong augmentation, SGD with
         weight decay, linear warm-up then cosine learning rate (stepped every iteration).
Stage 2  episodic prototypical fine-tuning: the stage-1 best encoder (130-class head dropped),
         N-way K-shot episodes from train_base, prototypical loss on cosine similarity with a
         learnable temperature, cosine learning rate.

Model selection in both stages: mean of 5-way 1-shot and 5-way 5-shot cosine-prototype accuracy
on val_internal (26 species never trained on), over fixed seeded episodes. Stage 2 starts with an
"epoch 0" evaluation of the stage-1 weights, so stage2_best.pth is never worse than stage 1.
val_official (39 species) is never loaded here.

Run folder (unique per run; nothing outside it is written):
    outputs/part_d_a/runs/<run_id>/
        config.json                 arguments, protocol hashes, species split, init record, env
        train_log.txt
        history_stage1.csv, history_stage2.csv, curves_stage1.png, curves_stage2.png
        checkpoints/stage{1,2}_{best,last}.pth   full resumable state
"""
import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.config import project_root, seed as default_seed
from src.part_d_bird_fewshot.part_d_a.common import (Logger, RUNS_DIR, atomic_save, check_writable, git_info, make_run_id,
                                            rng_state, seed_everything, seed_worker, set_rng_state)
from src.part_d_bird_fewshot.part_d_a.data import (CropDataset, EpisodeSampler, embed_dataset, eval_transform,
                                          split_episode, train_transform)
from src.part_d_bird_fewshot.part_d_a.metrics import episodic_accuracy
from src.part_d_bird_fewshot.part_d_a.model import (CosineClassifier, ProtoTemperature, build_encoder, proto_logits,
                                           prototypes, verify_from_scratch)
from src.part_d_bird_fewshot.part_d_a.protocol import PROTOCOL, TRAINING_ROLES, load_roles, protocol_info, verify_unchanged

CKPT_FORMAT = "part_da_run_v1"
EVAL_SEED_1SHOT, EVAL_SEED_5SHOT = 101, 105  # same episodes every epoch -> comparable selection


def cap_per_class(table, n):
    return table if not n else table.groupby("subclass", group_keys=False).head(n).reset_index(drop=True)


def warmup_cosine(total_steps, warmup_steps, floor=0.01):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


@torch.no_grad()
def evaluate_val_internal(encoder, val_ds, device, cfg):
    emb, lbl = embed_dataset(encoder, val_ds, device, batch_size=cfg["eval_batch"], workers=cfg["workers"])
    q = cfg["eval_query"]
    one = episodic_accuracy(emb, lbl, 5, 1, q, cfg["eval_episodes"], EVAL_SEED_1SHOT)
    five = episodic_accuracy(emb, lbl, 5, 5, q, cfg["eval_episodes"], EVAL_SEED_5SHOT)
    return {"val_5w1s": one["acc"], "val_5w1s_ci95": one["ci95"], "val_5w5s": five["acc"],
            "val_5w5s_ci95": five["ci95"], "select": (one["acc"] + five["acc"]) / 2}


def write_history(rows, csv_path, png_path, title, train_keys):
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[-1].keys())
        w.writeheader()
        w.writerows(rows)
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k in train_keys:
        ax[0].plot([r["epoch"] for r in rows if r.get(k) not in (None, "")],
                   [r[k] for r in rows if r.get(k) not in (None, "")], label=k)
    ax[0].set_title(f"{title}: training")
    ax[1].plot(ep, [r["val_5w1s"] for r in rows], label="5-way 1-shot")
    ax[1].plot(ep, [r["val_5w5s"] for r in rows], label="5-way 5-shot")
    ax[1].set_title("val_internal episodic accuracy")
    ax[2].plot(ep, [r["lr"] for r in rows], label="lr (end of epoch)")
    ax[2].set_title("learning rate")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(True)
        a.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=130)
    plt.close(fig)


def make_state(stage, epoch, encoder, extra, optimizer, scheduler, scaler, best, best_epoch, history, config, sampler_state=None, loader_state=None):
    return {"format": CKPT_FORMAT, "run_id": config["run_id"], "stage": stage, "epoch": epoch,
            "encoder_state_dict": encoder.state_dict(), "extra_state_dict": extra.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(), "best_select": best, "best_epoch": best_epoch,
            "history": history, "config": config, "rng_state": rng_state(),
            "sampler_state": sampler_state, "loader_rng_state": loader_state}


# ---------------------------------------------------------------- stage 1
def run_stage1(cfg, run_dir, roles, device, log, ck=None):
    train_ds = CropDataset(cap_per_class(roles["train_base"], cfg["max_per_class"]), train_transform())
    val_ds = CropDataset(cap_per_class(roles["val_internal"], cfg["max_per_class"]), eval_transform())
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    loader = DataLoader(train_ds, batch_size=cfg["s1_batch"], shuffle=True, drop_last=True, num_workers=cfg["workers"],
                        generator=g, worker_init_fn=seed_worker, pin_memory=device.type == "cuda")
    log(f"[stage 1] train_base {len(train_ds)} images / {len(train_ds.classes)} species | "
        f"val_internal {len(val_ds)} / {len(val_ds.classes)} | {len(loader)} iterations per epoch")

    # built right after seed_everything(seed): verify it is the untouched weights=None initialisation
    encoder = build_encoder()
    if ck is None:
        log(f"[stage 1] from-scratch check: {verify_from_scratch(encoder, cfg['seed'])}")
    encoder = encoder.to(device)  # on resume the weights come from this run's own checkpoint
    head = CosineClassifier(len(train_ds.classes), scale=cfg["s1_scale"],
                            margin=cfg["s1_margin"] if cfg["s1_head"] == "arcface" else 0.0).to(device)
    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=cfg["s1_lr"], momentum=0.9, nesterov=True, weight_decay=cfg["s1_wd"])
    total = cfg["s1_epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total, cfg["s1_warmup_epochs"] * len(loader)))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["s1_label_smoothing"])
    start, best, best_epoch, history = 1, -1.0, None, []
    if ck is not None:
        encoder.load_state_dict(ck["encoder_state_dict"])
        head.load_state_dict(ck["extra_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        start, best, best_epoch, history = ck["epoch"] + 1, ck["best_select"], ck["best_epoch"], ck["history"]["stage1"]
        set_rng_state(ck["rng_state"])
        g.set_state(ck["loader_rng_state"].cpu())

    for epoch in range(start, cfg["s1_epochs"] + 1):
        encoder.train()
        head.train()
        t0 = time.perf_counter()
        lr_start = opt.param_groups[0]["lr"]
        loss_sum = correct = seen = 0
        for x, y in tqdm(loader, desc=f"S1 {epoch}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=cfg["amp"]):
                logits = head(encoder(x), y)
                loss = crit(logits.float(), y)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"stage 1 loss became {loss.item()} at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.detach().argmax(1) == y).sum().item()  # with ArcFace this includes the margin
            seen += len(y)
        train_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        val = evaluate_val_internal(encoder, val_ds, device, cfg)
        val_time = time.perf_counter() - t1
        is_best = val["select"] > best
        if is_best:
            best, best_epoch = val["select"], epoch
        row = {"epoch": epoch, "train_loss": round(loss_sum / seen, 4), "train_acc": round(correct / seen, 4),
               **{k: round(v, 4) for k, v in val.items()}, "lr_start": round(lr_start, 6),
               "lr": round(opt.param_groups[0]["lr"], 6), "train_time_s": round(train_time, 1),
               "val_time_s": round(val_time, 1), "is_best": is_best}
        history.append(row)
        log(f"S1 epoch {epoch:03d}/{cfg['s1_epochs']} | loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
            f"val_internal 5w1s {val['val_5w1s']:.4f}±{val['val_5w1s_ci95']:.4f} 5w5s {val['val_5w5s']:.4f}"
            f"±{val['val_5w5s_ci95']:.4f} | lr {row['lr']:.5f} | {train_time:.0f}s+{val_time:.0f}s" + (" | best" if is_best else ""))
        state = make_state(1, epoch, encoder, head, opt, sched, scaler, best, best_epoch,
                           {"stage1": history, "stage2": []}, cfg, loader_state=g.get_state())
        atomic_save(state, run_dir / "checkpoints" / "stage1_last.pth")
        if is_best:
            atomic_save(state, run_dir / "checkpoints" / "stage1_best.pth")
        del state
        write_history(history, run_dir / "history_stage1.csv", run_dir / "curves_stage1.png", "stage 1",
                      ["train_loss", "train_acc"])
    log(f"[stage 1] done | best val_internal mean(1-shot, 5-shot) {best:.4f} at epoch {best_epoch}")
    return history


# ---------------------------------------------------------------- stage 2
def run_stage2(cfg, run_dir, roles, device, log, stage1_history, ck=None):
    train_ds = CropDataset(cap_per_class(roles["train_base"], cfg["max_per_class"]), train_transform())
    val_ds = CropDataset(cap_per_class(roles["val_internal"], cfg["max_per_class"]), eval_transform())
    way, shot, query = cfg["s2_way"], cfg["s2_shot"], cfg["s2_query"]
    sampler = EpisodeSampler(train_ds.labels, way, shot, query, cfg["s2_episodes"], seed=cfg["seed"] + 2)
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=cfg["workers"], worker_init_fn=seed_worker,
                        pin_memory=device.type == "cuda")

    encoder = build_encoder().to(device)
    temp = ProtoTemperature(cfg["s2_temp_init"]).to(device)
    params = list(encoder.parameters()) + list(temp.parameters())
    opt = torch.optim.SGD(params, lr=cfg["s2_lr"], momentum=0.9, nesterov=True, weight_decay=cfg["s2_wd"])
    total = cfg["s2_epochs"] * cfg["s2_episodes"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total, 0))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    crit = nn.CrossEntropyLoss()

    if ck is None:
        s1 = torch.load(run_dir / "checkpoints" / "stage1_best.pth", map_location=device, weights_only=False)
        encoder.load_state_dict(s1["encoder_state_dict"])  # the 130-class head is discarded
        log(f"[stage 2] initialised from stage1_best.pth (epoch {s1['epoch']}), 130-class head discarded | "
            f"{way}-way {shot}-shot {query}-query, {cfg['s2_episodes']} episodes per epoch")
        del s1
        val = evaluate_val_internal(encoder, val_ds, device, cfg)
        best, best_epoch = val["select"], 0
        history = [{"epoch": 0, "train_loss": "", "train_acc": "", **{k: round(v, 4) for k, v in val.items()},
                    "temperature": round(temp().item(), 4), "lr_start": "", "lr": round(opt.param_groups[0]["lr"], 6),
                    "train_time_s": 0, "val_time_s": "", "is_best": True}]
        log(f"S2 epoch 000 (stage-1 weights) | val_internal 5w1s {val['val_5w1s']:.4f} 5w5s {val['val_5w5s']:.4f}")
        state = make_state(2, 0, encoder, temp, opt, sched, scaler, best, best_epoch,
                           {"stage1": stage1_history, "stage2": history}, cfg, sampler_state=sampler.state())
        atomic_save(state, run_dir / "checkpoints" / "stage2_best.pth")
        del state
        start = 1
    else:
        encoder.load_state_dict(ck["encoder_state_dict"])
        temp.load_state_dict(ck["extra_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        best, best_epoch, history = ck["best_select"], ck["best_epoch"], ck["history"]["stage2"]
        start = ck["epoch"] + 1
        set_rng_state(ck["rng_state"])
        sampler.set_state(ck["sampler_state"])

    for epoch in range(start, cfg["s2_epochs"] + 1):
        encoder.train()
        t0 = time.perf_counter()
        lr_start = opt.param_groups[0]["lr"]
        loss_sum = acc_sum = 0.0
        for x, _ in tqdm(loader, desc=f"S2 {epoch}", leave=False):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=cfg["amp"]):
                emb = encoder(x).float()
            s_emb, s_lbl, q_emb, q_lbl = split_episode(emb, way, shot, query)
            s_lbl, q_lbl = s_lbl.to(device), q_lbl.to(device)
            logits = proto_logits(q_emb, prototypes(s_emb, s_lbl, way), temp())
            loss = crit(logits, q_lbl)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"stage 2 loss became {loss.item()} at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item()
            acc_sum += (logits.argmax(1) == q_lbl).float().mean().item()
        train_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        val = evaluate_val_internal(encoder, val_ds, device, cfg)
        val_time = time.perf_counter() - t1
        is_best = val["select"] > best
        if is_best:
            best, best_epoch = val["select"], epoch
        n = len(loader)
        row = {"epoch": epoch, "train_loss": round(loss_sum / n, 4), "train_acc": round(acc_sum / n, 4),
               **{k: round(v, 4) for k, v in val.items()}, "temperature": round(temp().item(), 4),
               "lr_start": round(lr_start, 6), "lr": round(opt.param_groups[0]["lr"], 6),
               "train_time_s": round(train_time, 1), "val_time_s": round(val_time, 1), "is_best": is_best}
        history.append(row)
        log(f"S2 epoch {epoch:03d}/{cfg['s2_epochs']} | proto loss {row['train_loss']:.4f} episode acc "
            f"{row['train_acc']:.4f} | val_internal 5w1s {val['val_5w1s']:.4f}±{val['val_5w1s_ci95']:.4f} 5w5s "
            f"{val['val_5w5s']:.4f}±{val['val_5w5s_ci95']:.4f} | T {row['temperature']:.2f} lr {row['lr']:.5f} | "
            f"{train_time:.0f}s+{val_time:.0f}s" + (" | best" if is_best else ""))
        state = make_state(2, epoch, encoder, temp, opt, sched, scaler, best, best_epoch,
                           {"stage1": stage1_history, "stage2": history}, cfg, sampler_state=sampler.state())
        atomic_save(state, run_dir / "checkpoints" / "stage2_last.pth")
        if is_best:
            atomic_save(state, run_dir / "checkpoints" / "stage2_best.pth")
        del state
        write_history(history, run_dir / "history_stage2.csv", run_dir / "curves_stage2.png", "stage 2",
                      ["train_loss", "train_acc"])
    log(f"[stage 2] done | best val_internal mean(1-shot, 5-shot) {best:.4f} at epoch {best_epoch} "
        f"(epoch 0 = stage-1 weights)")
    return history


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default=None)
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--seed", type=int, default=default_seed)
    p.add_argument("--workers", type=int, default=0, help="0 is safest on Windows")
    p.add_argument("--resume", default=None, help="a run's stage1_last.pth or stage2_last.pth")
    p.add_argument("--max-per-class", type=int, default=None, help="debug: cap images per species")
    # stage 1
    p.add_argument("--s1-epochs", type=int, default=100)
    p.add_argument("--s1-batch", type=int, default=64)
    p.add_argument("--s1-lr", type=float, default=0.1)
    p.add_argument("--s1-wd", type=float, default=5e-4)
    p.add_argument("--s1-warmup-epochs", type=int, default=3)
    p.add_argument("--s1-head", choices=["cosine", "arcface"], default="cosine")
    p.add_argument("--s1-scale", type=float, default=16.0)
    p.add_argument("--s1-margin", type=float, default=0.2, help="ArcFace margin (only with --s1-head arcface)")
    p.add_argument("--s1-label-smoothing", type=float, default=0.1)
    # stage 2
    p.add_argument("--s2-epochs", type=int, default=30)
    p.add_argument("--s2-episodes", type=int, default=300, help="episodes per epoch")
    p.add_argument("--s2-way", type=int, default=5)
    p.add_argument("--s2-shot", type=int, default=5)
    p.add_argument("--s2-query", type=int, default=10)
    p.add_argument("--s2-lr", type=float, default=0.005)
    p.add_argument("--s2-wd", type=float, default=5e-4)
    p.add_argument("--s2-temp-init", type=float, default=10.0)
    # selection episodes on val_internal
    p.add_argument("--eval-episodes", type=int, default=600)
    p.add_argument("--eval-query", type=int, default=15)
    p.add_argument("--eval-batch", type=int, default=128)
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.resume:
        resume = Path(args.resume)
        resume = (resume if resume.is_absolute() else project_root / resume).resolve()
        ck = torch.load(resume, map_location=device, weights_only=False)
        if ck.get("format") != CKPT_FORMAT:
            raise RuntimeError("not a Part D-a run checkpoint")
        cfg = ck["config"]
        verify_unchanged(cfg["data"])
        cfg["workers"] = args.workers
        run_dir = resume.parent.parent
    else:
        ck = None
        run_id = make_run_id(args.run_name)
        run_dir = Path(args.runs_dir).resolve() / run_id
        check_writable(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
        seed_everything(args.seed)
        init_record = verify_from_scratch(build_encoder(), args.seed)  # first build after seeding
        cfg = {"run_id": run_id, **{k: v for k, v in vars(args).items() if k not in ("resume", "runs_dir", "run_name")},
               "amp": device.type == "cuda", "protocol": PROTOCOL, "data": protocol_info(),
               "model": {"arch": "resnet18", "embedding_dim": 512, "embedding": "L2-normalised global-average-pool",
                         "input": "pad_to_square -> 224x224 RGB crop", "init_check": init_record},
               "selection_metric": "mean of 5-way 1-shot and 5-way 5-shot accuracy on val_internal",
               "env": {"python": platform.python_version(), "torch": torch.__version__,
                       "torchvision": torchvision.__version__, "device": str(device),
                       "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, **git_info()}}

    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    log = Logger(run_dir / "train_log.txt")
    try:
        return _train(cfg, args, ck, run_dir, device, log)
    finally:
        log.close()


def _train(cfg, args, ck, run_dir, device, log):
    seed_everything(cfg["seed"])
    roles = load_roles(TRAINING_ROLES)  # val_official is never loaded here
    log(f"=== Part D-a {cfg['run_id']} {'resumed from ' + str(args.resume) if ck else 'started'} "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    log(f"run_dir={run_dir} | device={device} | protocol={cfg['protocol']} | roles loaded: {', '.join(roles)}")
    log(f"from scratch: {cfg['model']['init_check']}")

    t_all = time.perf_counter()
    if ck is None or ck["stage"] == 1:
        s1_hist = run_stage1(cfg, run_dir, roles, device, log, ck)
        ck2 = None
    else:
        s1_hist, ck2 = ck["history"]["stage1"], ck
    if device.type == "cuda":
        torch.cuda.empty_cache()
    run_stage2(cfg, run_dir, roles, device, log, s1_hist, ck2)
    log(f"=== {cfg['run_id']} finished in {(time.perf_counter() - t_all) / 60:.1f} min ===")
    return run_dir


if __name__ == "__main__":
    main()
