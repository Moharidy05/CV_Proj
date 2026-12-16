import argparse
import json
import random
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as f

from src.data.config import image_exts, raw_data_dir, splits_dir
from src.part_b_segmentation.inference import load_segmentation_model
from src.part_c_detection.inference import crop_detected_bird, load_detector
from src.part_d_bird_fewshot.part_d_a.inference import (
    DEFAULT_NO_MATCH_THR as da_thr,
    embed as embed_da,
    load_encoder as load_da_enc,
)
from src.part_d_bird_fewshot.part_d_b.inference import embed_segmented_birds, load_segmented_encoder

ckpt_dir = root / "checkpoints"
default_ckpts = {
    "b": ckpt_dir / "part_b_yousef_resnet34_unet_best.pth",
    "c": ckpt_dir / "part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth",
    "da": ckpt_dir / "part_d_a_saif_hendy_resnet18_scratch_cropped_best.pth",
    "db": ckpt_dir / "part_d_b_ahmed_resnet18_segmented_best.pth",
}


def resolve_path(p, fallback):
    if not p:
        return fallback
    path = Path(p)
    return path if path.is_absolute() else root / path


def load_cropped_enc(ckpt, device):
    raw = torch.load(ckpt, map_location=device, weights_only=False)
    if isinstance(raw, dict) and raw.get("format") == "part_da_run_v1":
        model, device = load_da_enc(checkpoint_path=ckpt, device=device)
        if getattr(model, "no_match_thr", None) is None:
            model.no_match_thr = da_thr
        return model, "part_da_v1", device
    model, device = load_segmented_encoder(checkpoint_path=ckpt, device=device)
    return model, "embed_net", device


def read_candidates(paths):
    items = [Path(p) for p in paths]
    if len(items) == 1 and items[0].is_dir():
        folder = items[0]
        # accept either class subfolders or flat images
        grouped = {}
        for sub in sorted(folder.iterdir()):
            if sub.is_dir():
                imgs = [p for p in sorted(sub.iterdir()) if p.is_file() and p.suffix.lower() in image_exts]
                if imgs:
                    grouped[sub.name] = imgs
        if grouped:
            return grouped
        flat = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in image_exts]
        if not flat:
            raise FileNotFoundError(f"no images found in {folder}")
        return {p.stem: [p] for p in flat}

    return {p.stem: [p] for p in items if p.is_file() and p.suffix.lower() in image_exts}


def compare_anchor(anchor, cands, embed_fn):
    a_emb = embed_fn([anchor])[0]
    names = list(cands.keys())
    sims = []
    for name in names:
        embs = embed_fn(cands[name])
        proto = f.normalize(embs.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
        sims.append(float(torch.dot(proto, a_emb).item()))
    return names, np.array(sims, dtype=np.float64)


def sample_unseen_episode(n_way=5, k_shot=3):
    df = pd.read_csv(splits_dir / "part_d_bird_fewshot_val.csv")
    rng = random.SystemRandom()
    species = sorted(df["subclass"].unique())
    chosen = rng.sample(species, min(n_way, len(species)))
    anchor_sp = chosen[0]

    anchor_rows = df[df["subclass"] == anchor_sp].reset_index(drop=True)
    anc_idx = rng.randrange(len(anchor_rows))
    anchor = raw_data_dir / str(anchor_rows.iloc[anc_idx]["image_path"]).replace("\\", "/")

    cands = {}
    for sp in chosen:
        rows = df[df["subclass"] == sp].reset_index(drop=True)
        pool = [i for i in range(len(rows)) if not (sp == anchor_sp and i == anc_idx)]
        picks = rng.sample(pool, min(k_shot, len(pool)))
        cands[sp] = [raw_data_dir / str(rows.iloc[i]["image_path"]).replace("\\", "/") for i in picks]

    keys = list(cands.keys())
    rng.shuffle(keys)
    return anchor, anchor_sp, {k: cands[k] for k in keys}


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--anchor", default=None)
    p.add_argument("--candidates", "--candidates-dir", dest="candidates", nargs="+", default=None)
    p.add_argument("--mode", default="both", choices=["cropped", "segmented", "both"])
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--no-preprocess", action="store_true")
    p.add_argument("--part-c-ckpt", default=None)
    p.add_argument("--part-da-ckpt", default=None)
    p.add_argument("--part-b-ckpt", default=None)
    p.add_argument("--part-db-ckpt", default=None)
    p.add_argument("--output-dir", default="outputs/individual_test")
    p.add_argument("--device", default=None, choices=["cuda", "cpu"])
    return p


def run_fewshot(argv=None):
    args = make_parser().parse_args(argv)
    anchor_gt = None
    if args.anchor and args.candidates:
        anchor = Path(args.anchor)
        cands = read_candidates(args.candidates)
        cand_src = [str(p) for p in args.candidates]
    elif not args.anchor and not args.candidates:
        anchor, anchor_gt, cands = sample_unseen_episode()
        cand_src = ["random_val_unseen"]
    else:
        raise ValueError("pass both --anchor and --candidates, or omit both")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = resolve_path(args.output_dir, root / "outputs" / "individual_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    names = list(cands.keys())
    sims_crop = sims_seg = None
    thrs = []

    if args.mode in ("cropped", "both"):
        det_model = None
        if not args.no_preprocess:
            det_model, device = load_detector(resolve_path(args.part_c_ckpt, default_ckpts["c"]), device=device)
            if getattr(det_model, "crop_score_thr", None) is None:
                det_model.crop_score_thr = 0.0

        da_model, da_kind, device = load_cropped_enc(resolve_path(args.part_da_ckpt, default_ckpts["da"]), device)

        def embed_crop(imgs):
            if da_kind == "part_da_v1":
                return embed_da(da_model, imgs, device, detector=det_model, det_device=device)[0]
            prepped = [crop_detected_bird(det_model, im, device)[0] if det_model else im for im in imgs]
            return embed_segmented_birds(da_model, prepped, device, seg_model=None)[0]

        _, sims_crop = compare_anchor(anchor, cands, embed_crop)
        if getattr(da_model, "no_match_thr", None) is not None:
            thrs.append(float(da_model.no_match_thr))

    if args.mode in ("segmented", "both"):
        seg_model = None
        if not args.no_preprocess:
            seg_model, device = load_segmentation_model(resolve_path(args.part_b_ckpt, default_ckpts["b"]), device=device)

        db_model, device = load_segmented_encoder(resolve_path(args.part_db_ckpt, default_ckpts["db"]), device=device)
        _, sims_seg = compare_anchor(
            anchor,
            cands,
            lambda imgs: embed_segmented_birds(db_model, imgs, device, seg_model=seg_model, seg_device=device)[0],
        )
        if getattr(db_model, "no_match_thr", None) is not None:
            thrs.append(float(db_model.no_match_thr))

    if sims_crop is not None and sims_seg is not None:
        sims = 0.5 * (sims_crop + sims_seg)
    else:
        sims = sims_crop if sims_crop is not None else sims_seg

    thr = float(args.threshold) if args.threshold is not None else (float(np.mean(thrs)) if thrs else 0.355)
    order = np.argsort(-sims)
    best_i = int(order[0])
    best_name = names[best_i]
    best_sim = float(sims[best_i])
    matched = best_sim >= thr
    pred = best_name if matched else "no match"

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    rows = []
    for rank, idx in enumerate(order, start=1):
        i = int(idx)
        row = {
            "rank": rank,
            "candidate": names[i],
            "num_images": len(cands[names[i]]),
            "similarity": round(float(sims[i]), 4),
        }
        if sims_crop is not None:
            row["sim_cropped"] = round(float(sims_crop[i]), 4)
        if sims_seg is not None:
            row["sim_segmented"] = round(float(sims_seg[i]), 4)
        rows.append(row)

    pd.DataFrame(rows).to_csv(out_dir / "comparison_scores.csv", index=False)
    (out_dir / "result.txt").write_text(f"{pred}\n", encoding="utf-8")

    out = {
        "anchor": str(anchor),
        "candidates": cand_src,
        "mode": args.mode,
        "result": pred,
        "best_candidate": best_name,
        "best_similarity": round(best_sim, 4),
        "threshold": round(thr, 4),
        "matched": matched,
        "inference_time_ms": round(ms, 2),
        "ranked_candidates": rows,
    }
    if anchor_gt:
        out["anchor_gt"] = anchor_gt
    with open(out_dir / "result.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    gt_tag = f" (gt: {anchor_gt})" if anchor_gt else ""
    print(f"anchor: {anchor.name}{gt_tag} | mode: {args.mode} | thr: {thr:.3f} | {ms:.1f} ms")
    for row in rows[:5]:
        print(f"  {row['rank']}. {row['candidate']} ({row['similarity']:.4f})")
    print(f"result: {pred}")
    return out


if __name__ == "__main__":
    run_fewshot()
