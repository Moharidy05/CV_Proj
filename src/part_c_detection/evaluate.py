"""Evaluate a saved detector on one subset of the da_safe protocol (see protocol.py).

Run the steps in this order, once each, after training has picked best.pth:

    python -m src.part_c_detection.evaluate --split calibration --checkpoint <run>/checkpoints/best.pth
    python -m src.part_c_detection.evaluate --split test          --checkpoint <run>/checkpoints/best.pth
    python -m src.part_c_detection.evaluate --split novel_species --checkpoint <run>/checkpoints/best.pth
    python -m src.part_c_detection.evaluate --split train_sample  --checkpoint <run>/checkpoints/best.pth

    calibration    613 images. Chooses the crop threshold and FREEZES it (crop_threshold.json is
                   never overwritten).
    test           620 images. The reported Part C metrics. Needs the frozen threshold and runs
                   only once per checkpoint (test_metrics.json is never overwritten).
    novel_species  2,293 Part D-a validation images: 39 species the detector never saw.
                   Report only; needs the frozen threshold; runs once.
    train_sample   600 seeded detector-training images (no augmentation), to measure the gap
                   between training-image crops and unseen-image crops.

--checkpoint may also be the baseline checkpoint (checkpoints/part_c_detector_best.pth), e.g.
`--split test` as a reference point: it never trained on the test images. A non-run
checkpoint has no frozen threshold, so only detection metrics are reported for it, and its
output goes to a new time-stamped folder.

Output folder (never one of the baseline run's files):
    run checkpoint       -> outputs/part_c/runs/<run_id>/eval/<best|last>/
    any other checkpoint -> outputs/part_c/eval/<checkpoint name>_<timestamp>/
    <split>_metrics.json  metrics (same code as training), images, manifest hash, threshold used
    crop_threshold.json   (calibration only) chosen threshold + full sweep
    samples_<split>/      drawn images (green = prediction, red = ground truth)

Crop threshold rule: crop the top-1 detection only if its score >= thr, otherwise use the
full image. Over a 0.00..0.95 grid pick the thr that maximises the mean IoU between the region
actually used (box or full image) and the ground-truth bird; ties go to the lowest thr.
With --max-val nothing is frozen and every file name gets a "_partial" suffix (debug only).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.config import project_root, seed as default_seed
from src.part_c_detection.dataset import BirdDetectionDataset, clip_box, detection_collate, parse_box
from src.part_c_detection.inference import DEFAULT_CKPT, load_detector
from src.part_c_detection.metrics import crop_threshold_sweep
from src.part_c_detection.protocol import PROTOCOL, check_protocol, split_info
from src.part_c_detection.train import check_not_baseline, run_validation, save_val_samples

CROP_THR_GRID = [round(float(t), 2) for t in np.arange(0.0, 0.96, 0.05)]
SPLITS = ("calibration", "test", "novel_species", "train_sample")
TRAIN_SAMPLE_SIZE = 600


def eval_dir_for(ckpt_path):
    """(output folder, tag, is_run_checkpoint)"""
    ckpt_path = Path(ckpt_path).resolve()
    run_dir = ckpt_path.parent.parent
    if ckpt_path.parent.name == "checkpoints" and (run_dir / "config.json").is_file():
        return run_dir / "eval" / ckpt_path.stem, run_dir.name, True
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return project_root / "outputs" / "part_c" / "eval" / f"{ckpt_path.stem}_{stamp}", ckpt_path.stem, False


def choose_crop_threshold(sweep):
    best = max(r["used_mean_iou"] for r in sweep)
    return min(r["score_thr"] for r in sweep if r["used_mean_iou"] == best)


def checkpoint_protocol(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    return cfg.get("protocol"), cfg.get("run_id")


def write_once(path, obj):
    if path.exists():
        raise SystemExit(f"{path} already exists; it is written once and never overwritten")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-val", type=int, default=None, help="debug: first N images, nothing is frozen")
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--out-dir", default=None, help="override the output folder")
    args = p.parse_args(argv)

    ckpt = Path(args.checkpoint) if args.checkpoint else DEFAULT_CKPT
    out_dir, tag, is_run = eval_dir_for(ckpt)
    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
    check_not_baseline(out_dir)

    protocol, run_id = checkpoint_protocol(ckpt)
    if is_run and protocol != PROTOCOL:
        raise SystemExit(f"run checkpoint uses protocol {protocol!r}, expected {PROTOCOL!r}")
    if args.split == "calibration" and not is_run:
        raise SystemExit("calibration freezes a threshold next to a run checkpoint; "
                         "pass outputs/part_c/runs/<run_id>/checkpoints/best.pth")

    partial = args.max_val is not None
    sfx = "_partial" if partial else ""
    thr_path = out_dir / "crop_threshold.json"
    frozen_thr = None
    if args.split != "calibration" and is_run:
        if not thr_path.is_file():
            raise SystemExit(f"no frozen crop threshold at {thr_path}; run --split calibration first")
        with open(thr_path) as f:
            frozen_thr = float(json.load(f)["crop_score_thr"])
    once = [f"{args.split}_metrics{sfx}.json"]
    if args.split == "calibration":
        once.append("crop_threshold_partial.json" if partial else "crop_threshold.json")
    for name in once:
        if (out_dir / name).exists():
            raise SystemExit(f"{out_dir / name} already exists; this split is evaluated once per checkpoint")
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = check_protocol()
    if args.split == "train_sample":
        src = splits["train"]
        idx = np.random.default_rng(default_seed).choice(len(src), TRAIN_SAMPLE_SIZE, replace=False)
        df = src.iloc[np.sort(idx)].reset_index(drop=True)
    else:
        df = splits[args.split]
    ds = BirdDetectionDataset(df, train=False, max_items=args.max_val)

    model, device = load_detector(ckpt)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=detection_collate)
    t0 = time.perf_counter()
    metrics, preds = run_validation(model, loader, device)

    # same clipped GT boxes the dataset gives the metrics, rebuilt without re-reading images
    sizes = list(zip(ds.df["width"].astype(float), ds.df["height"].astype(float)))
    gts = [torch.tensor([clip_box(parse_box(b), w, h)]) for b, (w, h) in zip(ds.df["bbox_xyxy"], sizes)]
    role = "train" if args.split == "train_sample" else args.split
    metrics.update({
        "split": args.split,
        "protocol": PROTOCOL,
        "manifest": split_info()["roles"][role],
        "num_images": len(ds),
        "partial": partial,
        "checkpoint": str(ckpt),
        "checkpoint_protocol": protocol,
        "run_id": run_id,
        "device": str(device),
        "total_eval_time_s": round(time.perf_counter() - t0, 1),
    })
    if args.split == "train_sample":
        metrics["sample_seed"] = default_seed

    # per-image top-1 confidence and IoU: shows how much room the crop threshold has
    from torchvision.ops import box_iou
    per_image = []
    for i, ((boxes, scores), gt) in enumerate(zip(preds, gts)):
        if len(boxes):
            b = int(torch.argmax(scores))
            per_image.append((float(scores[b]), box_iou(boxes[b:b + 1], gt).item()))
        else:
            per_image.append((0.0, 0.0))
    top = np.array([s for s, _ in per_image])
    order = np.argsort(top)
    metrics["top1_score"] = {
        "min": round(float(top.min()), 4), "p01": round(float(np.percentile(top, 1)), 4),
        "p05": round(float(np.percentile(top, 5)), 4), "median": round(float(np.median(top)), 4),
        **{f"n_below_{t}": int((top < t).sum()) for t in (0.5, 0.85, 0.9)},
        "lowest": [{"image_path": ds.df["image_path"][int(i)], "score": round(per_image[int(i)][0], 4),
                    "iou": round(per_image[int(i)][1], 4)} for i in order[:10]],
    }
    import pandas as pd
    pd.DataFrame({"image_path": ds.df["image_path"], "subclass": ds.df["subclass"],
                  "top1_score": [round(s, 4) for s, _ in per_image],
                  "top1_iou": [round(u, 4) for _, u in per_image]}
                 ).to_csv(out_dir / f"{args.split}_per_image{sfx}.csv", index=False)

    if args.split == "calibration":
        sweep = crop_threshold_sweep(preds, gts, sizes, CROP_THR_GRID)
        thr = choose_crop_threshold(sweep)
        chosen = next(r for r in sweep if r["score_thr"] == thr)
        crop_info = {
            "crop_score_thr": thr,
            "criterion": "max mean IoU(region used for the crop, GT box) on the da_safe calibration "
                         "subset; below thr the full image is used; ties -> lowest thr",
            "split": "calibration",
            "manifest": metrics["manifest"],
            "num_images": len(ds),
            "images_below_thr": round((1 - chosen["kept_frac"]) * len(ds)),
            "checkpoint": str(ckpt),
            "run_id": run_id,
            "sweep": sweep,
        }
        metrics["crop_score_thr"] = thr
        write_once(out_dir / ("crop_threshold_partial.json" if partial else "crop_threshold.json"), crop_info)
    elif frozen_thr is not None:
        metrics["crop_score_thr"] = frozen_thr
        metrics["crop_at_frozen_thr"] = crop_threshold_sweep(preds, gts, sizes, [frozen_thr])[0]

    write_once(out_dir / f"{args.split}_metrics{sfx}.json", metrics)
    save_val_samples(ds, preds, out_dir / f"samples_{args.split}{sfx}", n=args.samples, run_id=tag, epoch=None)
    print(json.dumps({k: v for k, v in metrics.items() if k != "manifest"}, indent=2))
    print(f"{args.split} evaluation -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
