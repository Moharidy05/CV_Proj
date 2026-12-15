"""Run the trained detector over every Part D image and save the DETECTED crops.

These crops are the input to Part D-a (few-shot on detected birds).

    python -m src.part_c_detection.make_crops --checkpoint outputs/part_c/runs/<run_id>/checkpoints/best.pth

Only a detector trained under the da_safe protocol (protocol.py) may produce these crops:
it never saw a Part D-a validation image or species. Other checkpoints (e.g. the baseline)
are refused unless --allow-unsafe-detector is given (debug only; the CSV records it).

The crop threshold is the frozen one from the calibration subset: crop_threshold.json, written
by `python -m src.part_c_detection.evaluate --split calibration --checkpoint ...`. --crop-thr
overrides it (debug only; recorded in the CSV). A detection below the threshold, or no
detection at all, falls back to the full image (accepted = False).

Output (run checkpoint -> inside the run folder, otherwise outputs/part_c/fewshot_crops):
    <out>/{train,val}/<species>/<image>.jpg
    <out>/detected_crops.csv
        image_path, subclass, split, crop_path, pred_xyxy, score, found, weak,
        gt_xyxy, iou_with_gt, detector_trained_on_it,
        accepted, crop_xyxy, crop_score_thr, crop_thr_source, checkpoint, detector_run_id,
        detector_protocol

`detector_trained_on_it` marks images in the detector's training set (7,308 Part D-a train
images). It is False for every Part D-a validation row (checked before writing).
"""
import argparse
import csv
import time
from pathlib import Path

import pandas as pd
import torch
from torchvision.ops import box_iou
from tqdm import tqdm

from src.data.config import project_root, splits_dir
from src.part_c_detection.protocol import PROTOCOL, check_protocol
from src.data.preprocessing import load_rgb
from src.part_c_detection.dataset import clip_box, parse_box, to_local_path
from src.part_c_detection.inference import DEFAULT_CKPT, crop_detected_bird, load_detector


def default_out_dir(ckpt_path):
    ckpt_path = Path(ckpt_path).resolve()
    run_dir = ckpt_path.parent.parent
    if ckpt_path.parent.name == "checkpoints" and (run_dir / "config.json").is_file():
        return run_dir / "fewshot_crops"
    return project_root / "outputs" / "part_c" / "fewshot_crops"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--crop-thr", type=float, default=None,
                   help="override the validation-calibrated crop threshold")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--max-per-split", type=int, default=None, help="debug only")
    p.add_argument("--allow-unsafe-detector", action="store_true",
                   help="debug only: accept a checkpoint not trained under the da_safe protocol")
    args = p.parse_args(argv)

    ckpt = Path(args.checkpoint) if args.checkpoint else DEFAULT_CKPT
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    det_protocol, det_run_id = cfg.get("protocol"), cfg.get("run_id")
    del ck
    if det_protocol != PROTOCOL and not args.allow_unsafe_detector:
        raise SystemExit(f"{ckpt} was not trained under the {PROTOCOL} protocol (it may have seen "
                         "Part D-a validation images); pass a run checkpoint from "
                         "outputs/part_c/runs/<run_id>/checkpoints/")

    model, device = load_detector(ckpt)
    thr = args.crop_thr if args.crop_thr is not None else model.crop_score_thr
    thr_source = "--crop-thr (manual override)" if args.crop_thr is not None else "eval/<ckpt>/crop_threshold.json"
    if thr is None:
        raise SystemExit("no frozen crop threshold for this checkpoint: run "
                         f"`python -m src.part_c_detection.evaluate --split calibration --checkpoint {ckpt}` "
                         "first, or pass --crop-thr explicitly")

    out_root = Path(args.out_dir).resolve() if args.out_dir else default_out_dir(ckpt)
    out_root.mkdir(parents=True, exist_ok=True)

    # images the detector trained on: its own protocol's training set
    if det_protocol == PROTOCOL:
        det_train = set(check_protocol()["train"]["image_path"])
    else:  # unsafe debug path: assume the original Part C training split
        det_train = set(pd.read_csv(splits_dir / "part_c_detection_train.csv")["image_path"])
    rows, t0 = [], time.perf_counter()

    for split in ("train", "val"):
        df = pd.read_csv(splits_dir / f"part_d_bird_fewshot_{split}.csv")
        if args.max_per_split:
            df = df.iloc[: args.max_per_split]
        for _, r in tqdm(df.iterrows(), total=len(df), desc=f"crops {split}"):
            src = to_local_path(r["image_path"])
            img = load_rgb(src)
            crop, det = crop_detected_bird(model, img, device, score_thr=thr)

            dst = out_root / split / r["subclass"] / (src.stem + ".jpg")
            dst.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dst, quality=95)

            gt = clip_box(parse_box(r["bbox_xyxy"]), *img.size)
            iou = box_iou(torch.tensor([det["box"]]), torch.tensor([gt])).item() if det["found"] else 0.0
            rows.append({
                "image_path": r["image_path"],
                "subclass": r["subclass"],
                "split": split,
                "crop_path": str(dst.relative_to(project_root)).replace("\\", "/")
                if dst.is_relative_to(project_root) else str(dst),
                "pred_xyxy": ",".join(f"{v:.2f}" for v in det["box"]),
                "score": round(det["score"], 4),
                "found": det["found"],
                "weak": det["weak"],
                "gt_xyxy": r["bbox_xyxy"],
                "iou_with_gt": round(iou, 4),
                "detector_trained_on_it": r["image_path"] in det_train,
                "accepted": det["accepted"],
                "crop_xyxy": ",".join(f"{v:.0f}" for v in det["crop_box"]),
                "crop_score_thr": thr,
                "crop_thr_source": thr_source,
                "checkpoint": str(ckpt),
                "detector_run_id": det_run_id,
                "detector_protocol": det_protocol,
            })

    leaked = [r["image_path"] for r in rows if r["split"] == "val" and r["detector_trained_on_it"]]
    if leaked and det_protocol == PROTOCOL:
        raise RuntimeError(f"{len(leaked)} Part D-a validation images were in the detector's training set")
    with open(out_root / "detected_crops.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    df = pd.DataFrame(rows)
    mins = (time.perf_counter() - t0) / 60
    print(f"saved {len(df)} crops in {mins:.1f} min -> {out_root} (crop threshold {thr})")
    for split in ("train", "val"):
        s = df[df["split"] == split]
        clean = s[~s["detector_trained_on_it"]]
        print(f"[{split}] mean IoU {s['iou_with_gt'].mean():.4f} | IoU>=0.5 {(s['iou_with_gt'] >= 0.5).mean():.4f} "
              f"| not found {(~s['found']).sum()} | below thr (full image) {(~s['accepted']).sum()} "
              f"| unseen-by-detector rows {len(clean)} (mean IoU {clean['iou_with_gt'].mean():.4f})")
    return out_root


if __name__ == "__main__":
    main()
