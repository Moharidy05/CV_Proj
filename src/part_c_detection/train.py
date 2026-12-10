"""Part C training: fine-tune Faster R-CNN (MobileNetV3-FPN, COCO weights) on bird boxes.

Data protocol "da_safe" (protocol.py): train on Part C train minus every Part D-a validation
image (7,308 images), select the best epoch on checkpoint_selection.csv (597). Calibration
(613) and final test (620) images are never loaded here. The same detector is the Part C
deliverable and produces all Part D-a crops.

Run from the repository root:
    python -m src.part_c_detection.train --run-name fresh
    python -m src.part_c_detection.train --epochs 12 --batch-size 4 --run-name fresh
    python -m src.part_c_detection.train --resume outputs/part_c/runs/<run_id>/checkpoints/last.pth

Every run gets its own id and directory; nothing outside it is written:
    outputs/part_c/runs/<run_id>/
        config.json                 arguments, model config, seed, versions, git commit
        train_log.txt               full console log
        training_history.csv        losses, metrics, learning rate, time per epoch
        training_curves.png
        checkpoints/best.pth        best epoch by mAP@0.5:0.95 on the selection subset (full state)
        checkpoints/last.pth        latest epoch (full training state, used by --resume)
        val_samples/epoch_XX/       <run_id>_epXX_valNNNN_<species>_iouX.XX.png + samples.csv
                                    green = predicted box + score, red = ground truth ("GT")

The first (baseline) run's files in checkpoints/ and outputs/part_c/ are never written to
and cannot be resumed from this script.

Learning-rate schedule: linear warm-up over the first iterations of epoch 1, then cosine
annealing stepped ONCE PER EPOCH, after that epoch's training steps and before its
validation. So epoch e trains with the cosine value for e-1; the history records the
learning rate the optimizer actually used (lr_start = first step, lr = last step).

"Validation" below means the checkpoint-selection subset. Its images are only used under
torch.no_grad() in eval mode (metrics, sample images and best-checkpoint selection), never
for gradient updates.
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.config import project_root, seed as default_seed
from src.part_c_detection.dataset import BirdDetectionDataset, clip_box, detection_collate, parse_box, to_local_path
from src.part_c_detection.inference import draw_detection
from src.part_c_detection.metrics import evaluate_detections
from src.part_c_detection.model import DEFAULT_MODEL_CONFIG, build_from_config, count_trainable
from src.part_c_detection.protocol import PROTOCOL, check_protocol, split_info, verify_unchanged

LOSS_KEYS = ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]
CKPT_FORMAT = "part_c_run_v1"
RUNS_DIR = project_root / "outputs" / "part_c" / "runs"
# first-run evidence: this script must never write into or resume from these
BASELINE_PATHS = [
    project_root / "checkpoints" / "part_c_detector_best.pth",
    project_root / "checkpoints" / "part_c_detector_last.pth",
    project_root / "outputs" / "part_c" / "train_log.txt",
    project_root / "outputs" / "part_c" / "training_history.csv",
    project_root / "outputs" / "part_c" / "training_curves.png",
    project_root / "outputs" / "part_c" / "val_samples",
]


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()


# ---------------------------------------------------------------- reproducibility
def seed_everything(seed):
    """Seeds Python, NumPy and PyTorch (CPU + all GPUs) and disables cuDNN autotuning.
    Remaining nondeterminism (documented, not removable without big slowdowns):
      * torchvision's CUDA roi_align backward uses atomicAdd, so gradients can differ in
        the last bits between runs; AMP float16 rounding amplifies this over epochs.
      * results differ between GPU models / driver / library versions.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    # DataLoader already gives every worker its own torch seed derived from the generator;
    # copy it into numpy/random too so any library using them is reproducible as well
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def set_rng_state(state):
    # RNG states must be CPU byte tensors (torch.load(map_location="cuda") moves them)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


# ---------------------------------------------------------------- run bookkeeping
def make_run_id(name=None):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{name}" if name else stamp


def check_not_baseline(path):
    p = path.resolve()
    for b in BASELINE_PATHS:
        b = b.resolve()
        if p == b or b in p.parents:
            raise RuntimeError(f"refusing to touch baseline evidence: {p}")


def git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project_root,
                                         stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=project_root,
                                             stderr=subprocess.DEVNULL, text=True).strip())
        return {"commit": commit, "dirty_worktree": dirty}
    except Exception:
        return {"commit": None, "dirty_worktree": None}


def atomic_save(obj, path):
    check_not_baseline(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    # never leaves a half-written checkpoint behind. On Windows the rename fails while another
    # process (antivirus, OneDrive sync) briefly holds the target, so retry for ~30 s.
    for attempt in range(12):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.5 * (attempt + 1))


def make_loader(ds, batch_size, shuffle, workers, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      collate_fn=detection_collate, generator=g, worker_init_fn=seed_worker,
                      persistent_workers=False)


# ---------------------------------------------------------------- train / validate
def train_one_epoch(model, loader, optimizer, scaler, device, epoch, warmup_iters):
    model.train()
    sums = {k: 0.0 for k in LOSS_KEYS}
    total, n_batches = 0.0, 0
    lr_first = lr_last = None
    use_amp = device.type == "cuda"

    for step, (images, targets) in enumerate(tqdm(loader, desc=f"Train {epoch}", leave=False)):
        # linear learning-rate warm-up during the first iterations of epoch 1
        if epoch == 1 and step < warmup_iters:
            factor = (step + 1) / warmup_iters
            for g in optimizer.param_groups:
                g["lr"] = g["initial_lr"] * factor

        lr_now = optimizer.param_groups[0]["lr"]
        lr_first = lr_now if lr_first is None else lr_first
        lr_last = lr_now

        images = [img.to(device, non_blocking=True) for img in images]
        targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]

        with torch.amp.autocast("cuda", enabled=use_amp):
            loss_dict = model(images, targets)  # in train mode the model returns its 4 losses
            loss = sum(loss_dict.values())

        if not math.isfinite(loss.item()):
            raise RuntimeError(f"loss became {loss.item()} at epoch {epoch} step {step}; lower --lr")

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()

        for k in LOSS_KEYS:
            sums[k] += loss_dict[k].item()
        total += loss.item()
        n_batches += 1

    out = {k: sums[k] / max(n_batches, 1) for k in LOSS_KEYS}
    out["loss_total"] = total / max(n_batches, 1)
    out["lr_start"], out["lr"] = lr_first, lr_last
    return out


@torch.no_grad()
def run_validation(model, loader, device):
    model.eval()
    preds, gts = [], []
    n_imgs, t_infer = 0, 0.0

    for images, targets in tqdm(loader, desc="Val", leave=False):
        images = [img.to(device) for img in images]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_infer += time.perf_counter() - t0
        n_imgs += len(images)

        for out, tgt in zip(outputs, targets):
            preds.append((out["boxes"].float().cpu(), out["scores"].float().cpu()))
            gts.append(tgt["boxes"].cpu())

    metrics = evaluate_detections(preds, gts)
    metrics["ms_per_image"] = 1000.0 * t_infer / max(n_imgs, 1)
    return metrics, preds


def save_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(ep, [h["loss_total"] for h in history], label="total")
    for k in LOSS_KEYS:
        ax[0].plot(ep, [h[k] for h in history], label=k, alpha=0.7)
    ax[0].set_title("Training losses")
    ax[1].plot(ep, [h["map50"] for h in history], label="mAP@0.5")
    ax[1].plot(ep, [h["map50_95"] for h in history], label="mAP@0.5:0.95")
    ax[1].set_title("Validation mAP")
    ax[2].plot(ep, [h["top1_mean_iou"] for h in history], label="top-1 mean IoU")
    ax[2].plot(ep, [h["top1_acc_iou50"] for h in history], label="top-1 IoU>=0.5")
    ax[2].set_title("Validation top-1 box quality")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(True)
        a.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def save_val_samples(dataset, preds, out_dir, n=12, run_id="run", epoch=None):
    """Draws the top-1 prediction (green) and the ground truth (red) for n evenly spaced
    validation images. preds[i] must belong to dataset row i (loader with shuffle=False)."""
    from src.data.preprocessing import load_rgb
    from torchvision.ops import box_iou

    check_not_baseline(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep = f"ep{epoch:02d}" if epoch is not None else "eval"
    idxs = torch.linspace(0, len(dataset) - 1, min(n, len(dataset))).long().tolist()
    rows = []
    for i in idxs:
        row = dataset.df.iloc[i]
        img = load_rgb(to_local_path(row["image_path"]))
        gt = clip_box(parse_box(row["bbox_xyxy"]), *img.size)
        boxes, scores = preds[i]
        if len(boxes):
            b = int(torch.argmax(scores))
            det = {"box": boxes[b].tolist(), "score": float(scores[b]), "found": True}
            iou = box_iou(boxes[b:b + 1], torch.tensor([gt])).item()
        else:
            det, iou = {"found": False, "score": 0.0}, 0.0
        caption = f"{run_id} | {ep} | val #{i} {row['subclass']} | IoU {iou:.2f}"
        vis = draw_detection(img, det, gt_box=gt, caption=caption)
        name = f"{run_id}_{ep}_val{i:04d}_{row['subclass']}_iou{iou:.2f}.png"
        vis.save(out_dir / name)
        rows.append({"run_id": run_id, "epoch": epoch, "val_index": i, "image_path": row["image_path"],
                     "file": name, "gt_xyxy": ",".join(f"{v:.2f}" for v in gt),
                     "pred_xyxy": ",".join(f"{v:.2f}" for v in det["box"]) if det["found"] else "",
                     "score": round(det["score"], 4), "iou": round(iou, 4)})
    with open(out_dir / "samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def build_state(model, optimizer, scheduler, scaler, loader_gen, epoch, best, best_epoch, history, metrics, config):
    return {
        "format": CKPT_FORMAT,
        "run_id": config["run_id"],
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_map50_95": best,
        "best_epoch": best_epoch,
        "history": history,
        "val_metrics": metrics,
        "config": config,
        "rng_state": rng_state(),
        "train_loader_rng_state": loader_gen.get_state(),  # shuffle order of later epochs
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--warmup-iters", type=int, default=300)
    p.add_argument("--seed", type=int, default=default_seed)
    p.add_argument("--workers", type=int, default=0)  # 0 is safest on Windows
    p.add_argument("--run-name", type=str, default=None, help="suffix for the run id")
    p.add_argument("--runs-dir", type=str, default=str(RUNS_DIR), help="parent folder of run directories")
    p.add_argument("--samples", type=int, default=12, help="validation images drawn per epoch")
    p.add_argument("--max-train", type=int, default=None, help="debug: use only N train images")
    p.add_argument("--max-val", type=int, default=None, help="debug: use only N val images")
    p.add_argument("--no-pretrained", action="store_true", help="debug only (Part C should use COCO weights)")
    p.add_argument("--resume", type=str, default=None, help="a run's checkpoints/last.pth to continue that run")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.resume:
        resume_path = Path(args.resume)
        resume_path = (resume_path if resume_path.is_absolute() else project_root / resume_path).resolve()
        check_not_baseline(resume_path)
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        if ck.get("format") != CKPT_FORMAT:
            raise RuntimeError("only checkpoints written by this script can be resumed "
                               "(the baseline run is kept for comparison; start a new run instead)")
        config = ck["config"]
        if config.get("protocol") != PROTOCOL:
            raise RuntimeError(f"run uses protocol {config.get('protocol')!r}, expected {PROTOCOL!r}")
        verify_unchanged(config["data"])
        config["workers"] = args.workers
        run_dir = resume_path.parent.parent
    else:
        ck = None
        run_id = make_run_id(args.run_name)
        run_dir = Path(args.runs_dir).resolve() / run_id
        check_not_baseline(run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)  # a new run never reuses a folder
        config = {
            "run_id": run_id,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "momentum": 0.9,
            "weight_decay": 1e-4,
            "warmup_iters": args.warmup_iters,
            "scheduler": "CosineAnnealingLR(T_max=epochs, eta_min=lr*0.01), stepped once per epoch after training",
            "grad_clip_norm": 10.0,
            "amp": device.type == "cuda",
            "workers": args.workers,
            "pretrained": "COCO_V1" if not args.no_pretrained else None,
            "max_train": args.max_train,
            "max_val": args.max_val,
            "samples_per_epoch": args.samples,
            "protocol": PROTOCOL,
            "data": split_info(),  # manifest paths + sha256, re-checked on --resume
            "selection_metric": "map50_95 on the checkpoint-selection subset",
            "model": dict(DEFAULT_MODEL_CONFIG),
            "env": {"python": platform.python_version(), "torch": torch.__version__,
                    "torchvision": torchvision.__version__, "device": str(device),
                    "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                    "cudnn_deterministic": True, "cudnn_benchmark": False, **git_info()},
        }

    run_id = config["run_id"]
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    log = Logger(run_dir / "train_log.txt")

    seed_everything(config["seed"])

    splits = check_protocol()  # counts, disjointness, no Part D-a val image or species
    train_ds = BirdDetectionDataset(splits["train"], train=True, max_items=config["max_train"])
    val_ds = BirdDetectionDataset(splits["selection"], train=False, max_items=config["max_val"])
    overlap = set(train_ds.df["image_path"]) & set(val_ds.df["image_path"])
    if overlap:
        raise RuntimeError(f"{len(overlap)} images are in both train and selection splits")
    train_loader = make_loader(train_ds, config["batch_size"], True, config["workers"], config["seed"])
    val_loader = make_loader(val_ds, config["batch_size"], False, config["workers"], config["seed"])

    model = build_from_config(config["model"], pretrained=config["pretrained"] is not None).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=config["lr"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    for g in optimizer.param_groups:
        g["initial_lr"] = config["lr"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"],
                                                           eta_min=config["lr"] * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])

    start_epoch, best, best_epoch, history = 1, -1.0, None, []
    if ck is not None:
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch, best, best_epoch = ck["epoch"] + 1, ck["best_map50_95"], ck["best_epoch"]
        history = ck["history"]
        set_rng_state(ck["rng_state"])
        train_loader.generator.set_state(ck["train_loader_rng_state"].cpu())
        log(f"=== resumed {run_id} from epoch {ck['epoch']} ({resume_path}) ===")
        del ck

    log(f"=== Part C training {run_id} started {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    log(f"run_dir={run_dir}")
    log(f"protocol={config['protocol']} | train={len(train_ds)} selection(val)={len(val_ds)} "
        f"| calibration and test subsets are not loaded")
    log(f"device={device} | train={len(train_ds)} val={len(val_ds)} | epochs={config['epochs']} "
        f"batch={config['batch_size']} lr={config['lr']} seed={config['seed']} | "
        f"pretrained={config['pretrained']} | trainable params={count_trainable(model):,}")

    warmup_iters = min(config["warmup_iters"], len(train_loader))
    total_start = time.perf_counter()

    for epoch in range(start_epoch, config["epochs"] + 1):
        t0 = time.perf_counter()
        losses = train_one_epoch(model, train_loader, optimizer, scaler, device, epoch, warmup_iters)
        train_time = time.perf_counter() - t0
        scheduler.step()  # once per epoch, after training: sets the LR for the NEXT epoch

        t1 = time.perf_counter()
        metrics, preds = run_validation(model, val_loader, device)
        val_time = time.perf_counter() - t1

        is_best = metrics["map50_95"] > best
        if is_best:
            best, best_epoch = metrics["map50_95"], epoch

        row = {"epoch": epoch, **{k: round(v, 4) for k, v in losses.items() if k not in ("lr", "lr_start")},
               **{k: round(v, 4) for k, v in metrics.items()},
               "lr_start": round(losses["lr_start"], 6), "lr": round(losses["lr"], 6),
               "train_time_s": round(train_time, 1), "val_time_s": round(val_time, 1),
               "is_best": is_best}
        history.append(row)

        log(f"Epoch {epoch:02d}/{config['epochs']} | lr {losses['lr']:.6f}"
            + (f" (warm-up from {losses['lr_start']:.6f})" if losses["lr_start"] != losses["lr"] else "")
            + f" | train {train_time:.0f}s val {val_time:.0f}s | "
            f"loss {losses['loss_total']:.4f} (cls {losses['loss_classifier']:.3f} "
            f"box {losses['loss_box_reg']:.3f} obj {losses['loss_objectness']:.3f} "
            f"rpn {losses['loss_rpn_box_reg']:.3f}) | mAP50 {metrics['map50']:.4f} "
            f"mAP50-95 {metrics['map50_95']:.4f} | P {metrics['precision_iou50_s50']:.4f} "
            f"R {metrics['recall_iou50_s50']:.4f} @score0.5 | top1 IoU {metrics['top1_mean_iou']:.4f} "
            f"acc@0.5 {metrics['top1_acc_iou50']:.4f} | {metrics['ms_per_image']:.1f} ms/img")

        state = build_state(model, optimizer, scheduler, scaler, train_loader.generator, epoch, best, best_epoch, history, metrics, config)
        atomic_save(state, ckpt_dir / "last.pth")
        if is_best:
            atomic_save(state, ckpt_dir / "best.pth")
            log(f"  -> new best (mAP50-95 {best:.4f}) saved to checkpoints/best.pth")
        del state

        save_val_samples(val_ds, preds, run_dir / "val_samples" / f"epoch_{epoch:02d}",
                         n=config["samples_per_epoch"], run_id=run_id, epoch=epoch)

        with open(run_dir / "training_history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=history[0].keys())
            w.writeheader()
            w.writerows(history)
        save_curves(history, run_dir / "training_curves.png")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    log(f"=== {run_id} finished in {(time.perf_counter() - total_start) / 60:.1f} min | "
        f"best selection-subset mAP50-95 {best:.4f} (epoch {best_epoch}) ===")
    return run_dir


if __name__ == "__main__":
    main()
