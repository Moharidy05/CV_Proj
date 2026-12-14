"""Evaluate a Part D-a checkpoint. Run in this order, once each:

    python -m src.part_d_bird_fewshot.part_d_a.evaluate --split val_internal --checkpoint <run>/checkpoints/stage2_best.pth
    python -m src.part_d_bird_fewshot.part_d_a.evaluate --split val_official --checkpoint <run>/checkpoints/stage2_best.pth

val_internal  (26 species, already used for checkpoint selection)
              5-way 1-shot / 5-shot accuracy on fresh seeded episodes, then calibrates and
              FREEZES the "no match" cosine threshold on balanced anchor episodes (half match,
              half non-match; see metrics.py). no_match_threshold.json is never overwritten.
val_official  (39 species, never used before) the one-time final evaluation: 5-way 1-shot and
              5-shot accuracy, and open-set anchor episodes with the frozen threshold (precision,
              recall, F1, accuracy). Needs the frozen threshold; val_official_metrics.json is
              written once and never overwritten. Also reports embedding time per image.

Outputs: <run_dir>/eval/<checkpoint name>/{val_internal_metrics.json, no_match_threshold.json,
val_official_metrics.json}. --max-per-class is a debug option: results get a "_partial" suffix
and nothing is frozen.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data.config import project_root
from src.part_d_bird_fewshot.part_d_a.common import check_writable
from src.part_d_bird_fewshot.part_d_a.data import CropDataset, embed_dataset, eval_transform
from src.part_d_bird_fewshot.part_d_a.inference import load_encoder
from src.part_d_bird_fewshot.part_d_a.metrics import anchor_episodes, calibrate_threshold, episodic_accuracy, open_set_scores
from src.part_d_bird_fewshot.part_d_a.protocol import PROTOCOL, load_roles, protocol_info, verify_unchanged
from src.part_d_bird_fewshot.part_d_a.train import cap_per_class

SEEDS = {  # fixed and different from the training-selection episodes (101 / 105)
    "val_internal": {"1shot": 201, "5shot": 205, "anchor": 301},
    "val_official": {"1shot": 401, "5shot": 405, "anchor": 501},
}


def write_once(path, obj):
    if path.exists():
        raise SystemExit(f"{path} already exists; it is written once and never overwritten")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


@torch.no_grad()
def timing(encoder, ds, device, n=100):
    """ms per image for the encoder alone: batched (from embed_dataset) and one image at a time."""
    x = torch.stack([ds[i][0] for i in range(min(n, len(ds)))])
    for i in range(10):  # warm-up
        encoder(x[i:i + 1].to(device))
    ts = []
    for i in range(len(x)):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        encoder(x[i:i + 1].to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return {"single_image_ms_median": round(float(np.median(ts)), 2), "single_image_ms_mean": round(float(np.mean(ts)), 2),
            "images_timed": len(ts), "note": "encoder forward on a preprocessed 224x224 tensor; excludes "
            "image loading and the Part C detector"}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=["val_internal", "val_official"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=1000, help="episodes per few-shot setting")
    p.add_argument("--query", type=int, default=15)
    p.add_argument("--anchor-episodes", type=int, default=2000)
    p.add_argument("--n-candidates", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-per-class", type=int, default=None, help="debug only; nothing is frozen")
    args = p.parse_args(argv)

    ckpt = Path(args.checkpoint)
    ckpt = (ckpt if ckpt.is_absolute() else project_root / ckpt).resolve()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if cfg.get("protocol") != PROTOCOL:
        raise SystemExit(f"checkpoint protocol {cfg.get('protocol')!r} is not {PROTOCOL!r}")
    verify_unchanged(cfg["data"])
    del ck

    out_dir = ckpt.parent.parent / "eval" / ckpt.stem
    check_writable(out_dir)
    partial = args.max_per_class is not None
    sfx = "_partial" if partial else ""
    thr_file = out_dir / "no_match_threshold.json"
    metrics_file = out_dir / f"{args.split}_metrics{sfx}.json"
    if metrics_file.exists():
        raise SystemExit(f"{metrics_file} already exists; {args.split} is evaluated once per checkpoint")
    if args.split == "val_internal" and not partial and thr_file.exists():
        raise SystemExit(f"{thr_file} already exists; the threshold is frozen")
    frozen = None
    if args.split == "val_official":
        if not thr_file.is_file():
            raise SystemExit(f"no frozen threshold at {thr_file}; run --split val_internal first")
        with open(thr_file) as f:
            frozen = json.load(f)["no_match_thr"]
    out_dir.mkdir(parents=True, exist_ok=True)

    table = load_roles((args.split,))[args.split]
    ds = CropDataset(cap_per_class(table, args.max_per_class), eval_transform())
    encoder, device = load_encoder(ckpt)
    t0 = time.perf_counter()
    emb, lbl = embed_dataset(encoder, ds, device, batch_size=args.batch_size)
    embed_s = time.perf_counter() - t0
    s = SEEDS[args.split]
    res = {
        "split": args.split, "protocol": PROTOCOL, "partial": partial, "checkpoint": str(ckpt),
        "run_id": cfg["run_id"], "manifests": protocol_info()["manifests"],
        "images": len(ds), "species": len(ds.classes),
        "5way_1shot": episodic_accuracy(emb, lbl, 5, 1, args.query, args.episodes, s["1shot"]),
        "5way_5shot": episodic_accuracy(emb, lbl, 5, 5, args.query, args.episodes, s["5shot"]),
        "embed_time_s": round(embed_s, 1),
        "batched_ms_per_image_incl_loading": round(1000 * embed_s / len(ds), 2),
        "timing": timing(encoder, ds, device),
    }
    ep = anchor_episodes(emb, lbl, args.n_candidates, args.anchor_episodes, s["anchor"])
    res["anchor_episodes"] = {"n_candidates": args.n_candidates, "episodes": args.anchor_episodes,
                              "seed": s["anchor"], "balanced": "half match / half non-match"}
    if args.split == "val_internal":
        thr, sweep = calibrate_threshold(ep)
        res["no_match_thr"] = thr
        res["open_set_at_thr"] = open_set_scores(ep, thr)
        if res["open_set_at_thr"]["no_match_rate"] >= 0.95 or res["open_set_at_thr"]["no_match_rate"] <= 0.05:
            # embeddings do not separate match from non-match: the "best" threshold answers
            # (almost) always the same way. Keep it frozen as computed, but make it visible.
            res["warning"] = ("degenerate threshold: answers 'no match' for "
                              f"{res['open_set_at_thr']['no_match_rate']:.0%} of episodes")
            print("WARNING:", res["warning"])
        info = {"no_match_thr": thr, "warning": res.get("warning"), "criterion": "max accuracy on balanced val_internal anchor episodes; "
                "ties -> middle of the best plateau", "checkpoint": str(ckpt), "run_id": cfg["run_id"],
                "episodes": res["anchor_episodes"], "at_thr": res["open_set_at_thr"],
                "sweep": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in sweep]}
        write_once(out_dir / ("no_match_threshold_partial.json" if partial else "no_match_threshold.json"), info)
    else:
        res["no_match_thr"] = frozen
        res["open_set_at_frozen_thr"] = open_set_scores(ep, frozen)
    write_once(metrics_file, res)
    show = {k: v for k, v in res.items() if k not in ("manifests",)}
    print(json.dumps(show, indent=2))
    print(f"{args.split} evaluation -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
