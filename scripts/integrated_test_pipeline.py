import argparse
import random
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import pandas as pd
import torch

from src.data.config import image_exts, raw_data_dir, seg_class_map, splits_dir
from src.data.preprocessing import apply_seg_mask, crop_bird, load_mask, load_rgb, mask_to_multiclass
from src.part_a_classification.inference import load_parent_classifier, predict_parent_class
from src.part_b_segmentation.inference import load_segmentation_model, segment_image
from src.part_c_detection.inference import crop_detected_bird, draw_detection, load_detector
from src.part_d_bird_fewshot.part_d_a.inference import (
    DEFAULT_NO_MATCH_THR as da_thr,
    build_prototypes as build_da_protos,
    classify as classify_da,
    load_encoder as load_da_enc,
    load_gallery as load_da_gallery,
    save_gallery as save_da_gallery,
)
from src.part_d_bird_fewshot.part_d_b.inference import (
    build_segmented_prototypes,
    classify_segmented_bird,
    load_segmented_encoder,
    load_segmented_gallery,
    save_segmented_gallery,
)
from src.part_e_pet_recognition.inference import load_pet_classifier, predict_pet_breed

ckpt_dir = root / "checkpoints"
default_ckpts = {
    "a": ckpt_dir / "part_a_abdelrahman_yasser_efficientnet_b0_best.pth",
    "b": ckpt_dir / "part_b_yousef_resnet34_unet_best.pth",
    "c": ckpt_dir / "part_c_saif_hendy_fasterrcnn_mobilenetv3_best.pth",
    "da": ckpt_dir / "part_d_a_saif_hendy_resnet18_scratch_cropped_best.pth",
    "db": ckpt_dir / "part_d_b_ahmed_resnet18_segmented_best.pth",
    "e": ckpt_dir / "part_e_badr_sabry_resnet18_pet_segmented_best.pth",
}


def resolve_path(p, fallback):
    if not p:
        return fallback
    path = Path(p)
    return path if path.is_absolute() else root / path


def get_images(input_path):
    p = Path(input_path)
    if p.is_file():
        return [p]
    imgs = [x for x in sorted(p.iterdir()) if x.is_file() and x.suffix.lower() in image_exts]
    if not imgs:
        raise FileNotFoundError(f"no images found in {p}")
    return imgs


def load_cropped_enc(ckpt, device):
    raw = torch.load(ckpt, map_location=device, weights_only=False)
    if isinstance(raw, dict) and raw.get("format") == "part_da_run_v1":
        model, device = load_da_enc(checkpoint_path=ckpt, device=device)
        if getattr(model, "no_match_thr", None) is None:
            model.no_match_thr = da_thr
        return model, "part_da_v1", device
    model, device = load_segmented_encoder(checkpoint_path=ckpt, device=device)
    return model, "embed_net", device


def read_support_dir(support_dir):
    support = {}
    for sub in sorted(Path(support_dir).iterdir()):
        if sub.is_dir():
            imgs = [p for p in sorted(sub.iterdir()) if p.is_file() and p.suffix.lower() in image_exts]
            if imgs:
                support[sub.name] = imgs
    return support


def read_support_splits(mode, k=5):
    df = pd.concat([
        pd.read_csv(splits_dir / "part_d_bird_fewshot_train.csv"),
        pd.read_csv(splits_dir / "part_d_bird_fewshot_val.csv"),
    ], ignore_index=True)
    support = {}
    for sp, grp in df.groupby("subclass", sort=True):
        imgs = []
        for _, row in grp.head(k).iterrows():
            img = load_rgb(raw_data_dir / str(row["image_path"]).replace("\\", "/"))
            if mode == "cropped" and pd.notna(row.get("bbox_xyxy")) and row["bbox_xyxy"] != "":
                box = [float(v) for v in str(row["bbox_xyxy"]).split(",")]
                img = crop_bird(img, box)
            elif mode == "segmented" and pd.notna(row.get("mask_path")) and row["mask_path"] != "":
                raw_m = load_mask(raw_data_dir / str(row["mask_path"]).replace("\\", "/"))
                img = apply_seg_mask(img, mask_to_multiclass(raw_m, "bird"), seg_class_map["bird"])
            imgs.append(img)
        if imgs:
            support[str(sp)] = imgs
    return support


def get_cropped_gallery(model, kind, device, det_model, gal_path, cache, support_dir, k, rebuild):
    if gal_path:
        return load_da_gallery(gal_path)
    if cache.is_file() and not rebuild:
        return load_da_gallery(cache)

    if support_dir:
        raw_sup = read_support_dir(support_dir)
        support = {sp: [crop_detected_bird(det_model, im, device)[0] for im in imgs] for sp, imgs in raw_sup.items()}
    else:
        # ground-truth boxes avoid running the detector across all 195 support species
        support = read_support_splits("cropped", k=k)

    if kind == "part_da_v1":
        labels, protos = build_da_protos(model, support, device, detector=None)
    else:
        labels, protos = build_segmented_prototypes(model, support, device, seg_model=None)

    cache.parent.mkdir(parents=True, exist_ok=True)
    save_da_gallery(cache, labels, protos, model)
    return labels, protos


def get_segmented_gallery(model, device, seg_model, gal_path, cache, support_dir, k, rebuild):
    if gal_path:
        return load_segmented_gallery(gal_path)
    if cache.is_file() and not rebuild:
        return load_segmented_gallery(cache)

    if support_dir:
        support = read_support_dir(support_dir)
        labels, protos = build_segmented_prototypes(model, support, device, seg_model=seg_model, seg_device=device)
    else:
        support = read_support_splits("segmented", k=k)
        labels, protos = build_segmented_prototypes(model, support, device, seg_model=None)

    save_segmented_gallery(cache, labels, protos, model)
    return labels, protos


def sample_val_images():
    df = pd.read_csv(splits_dir / "part_a_classification_val.csv")
    rng = random.SystemRandom()
    picked = []
    for parent in ("bird", "cat", "dog"):
        sub = df[df["parent_class"] == parent]
        row = sub.iloc[rng.randrange(len(sub))]
        picked.append(raw_data_dir / str(row["image_path"]).replace("\\", "/"))
    return picked


def clear_stale_outputs(out_dir):
    # keep cached bird prototype galleries intact
    for p in out_dir.iterdir():
        if p.is_file() and p.suffix.lower() in (".txt", ".png", ".csv"):
            p.unlink()


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--input", "--input-dir", dest="input_path", default=None)
    p.add_argument("--output-dir", default="outputs/integrated_pipeline")
    p.add_argument("--bird-branch", default="both", choices=["both", "cropped", "segmented"])
    p.add_argument("--bird-primary", default="auto", choices=["auto", "cropped", "segmented"])
    p.add_argument("--bird-support-dir", default=None)
    p.add_argument("--support-per-class", type=int, default=5)
    p.add_argument("--gallery-da", default=None)
    p.add_argument("--gallery-db", default=None)
    p.add_argument("--rebuild-galleries", action="store_true")
    p.add_argument("--part-a-ckpt", default=None)
    p.add_argument("--part-b-ckpt", default=None)
    p.add_argument("--part-c-ckpt", default=None)
    p.add_argument("--part-da-ckpt", default=None)
    p.add_argument("--part-db-ckpt", default=None)
    p.add_argument("--part-e-ckpt", default=None)
    p.add_argument("--device", default=None, choices=["cuda", "cpu"])
    return p


def run_pipeline(argv=None):
    args = make_parser().parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = resolve_path(args.output_dir, root / "outputs" / "integrated_pipeline")
    out_dir.mkdir(parents=True, exist_ok=True)
    gal_dir = out_dir / "galleries"

    if args.input_path:
        imgs = get_images(args.input_path)
    else:
        imgs = sample_val_images()
        missing = [str(p) for p in imgs if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"validation images not found: {', '.join(missing)}")
    print(f"running on {len(imgs)} image(s) | device: {device}")

    pa_model, device = load_parent_classifier(resolve_path(args.part_a_ckpt, default_ckpts["a"]), device=device)
    pb_model, device = load_segmentation_model(resolve_path(args.part_b_ckpt, default_ckpts["b"]), device=device)
    pc_model, device = load_detector(resolve_path(args.part_c_ckpt, default_ckpts["c"]), device=device)
    if getattr(pc_model, "crop_score_thr", None) is None:
        pc_model.crop_score_thr = 0.0
    pe_model, pet_idx_to_cls, device = load_pet_classifier(
        resolve_path(args.part_e_ckpt, default_ckpts["e"]), mode="segmented", device=device
    )

    use_da = args.bird_branch in ("both", "cropped")
    use_db = args.bird_branch in ("both", "segmented")
    da_model = da_kind = da_labels = da_protos = None
    db_model = db_labels = db_protos = None

    if use_da:
        da_model, da_kind, device = load_cropped_enc(resolve_path(args.part_da_ckpt, default_ckpts["da"]), device)
        da_labels, da_protos = get_cropped_gallery(
            da_model, da_kind, device, pc_model, args.gallery_da,
            gal_dir / "part_d_a_gallery.pth", args.bird_support_dir,
            args.support_per_class, args.rebuild_galleries,
        )

    if use_db:
        db_model, device = load_segmented_encoder(resolve_path(args.part_db_ckpt, default_ckpts["db"]), device=device)
        db_labels, db_protos = get_segmented_gallery(
            db_model, device, pb_model, args.gallery_db,
            gal_dir / "part_d_b_gallery.pth", args.bird_support_dir,
            args.support_per_class, args.rebuild_galleries,
        )

    if not args.input_path:
        # clear only once images and models are ready, so a failed start keeps the old results
        clear_stale_outputs(out_dir)

    rows = []
    t_start = time.perf_counter()

    for img_path in imgs:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        img = load_rgb(img_path)
        stem = img_path.stem

        parent, conf, _ = predict_parent_class(img, model=pa_model, device=device, return_probs=True)
        _, fg, color_mask = segment_image(pb_model, img, device, parent_class=parent)
        color_mask.save(out_dir / f"{stem}_segmentation_mask.png")
        fg.save(out_dir / f"{stem}_segmented_foreground.png")

        row = {
            "image_name": img_path.name,
            "parent_class": parent,
            "parent_confidence": round(conf, 4),
            "subclass": "",
            "bird_cropped_pred": "",
            "bird_cropped_sim": None,
            "bird_segmented_pred": "",
            "bird_segmented_sim": None,
            "pet_confidence": None,
            "det_score": None,
            "det_box": "",
        }

        if parent == "bird":
            crop, det = crop_detected_bird(pc_model, img, device)
            draw_detection(img, det).save(out_dir / f"{stem}_detection.png")
            row["det_score"] = round(float(det["score"]), 4)
            row["det_box"] = ",".join(f"{v:.1f}" for v in det["box"])

            da_res = db_res = None
            if use_da:
                if da_kind == "part_da_v1":
                    da_res = classify_da(da_model, crop, da_labels, da_protos, device, detector=None)
                else:
                    da_res = classify_segmented_bird(da_model, crop, da_labels, da_protos, device, seg_model=None)
                row["bird_cropped_pred"] = da_res["label"]
                row["bird_cropped_sim"] = round(float(da_res["similarity"]), 4)

            if use_db:
                db_res = classify_segmented_bird(db_model, fg, db_labels, db_protos, device, seg_model=None)
                row["bird_segmented_pred"] = db_res["label"]
                row["bird_segmented_sim"] = round(float(db_res["similarity"]), 4)

            if args.bird_primary == "cropped" and da_res:
                sub = da_res["label"]
            elif args.bird_primary == "segmented" and db_res:
                sub = db_res["label"]
            elif da_res and db_res:
                sub = da_res["label"] if da_res["similarity"] >= db_res["similarity"] else db_res["label"]
            else:
                sub = (da_res or db_res)["label"]
        else:
            pet_res = predict_pet_breed(fg, pe_model, pet_idx_to_cls, device)
            sub = pet_res["breed"]
            row["pet_confidence"] = round(float(pet_res["confidence"]), 4)

        row["subclass"] = sub
        (out_dir / f"{stem}.txt").write_text(f"{parent}\n{sub}\n", encoding="utf-8")

        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        row["inference_time_ms"] = round(ms, 2)
        rows.append(row)

        msg = f"{img_path.name} -> {parent} / {sub}"
        if parent == "bird":
            msg += f" (crop={row['bird_cropped_pred']}:{row['bird_cropped_sim']}, seg={row['bird_segmented_pred']}:{row['bird_segmented_sim']})"
        print(f"{msg} ({ms:.1f} ms)")

    total = time.perf_counter() - t_start
    pd.DataFrame(rows).to_csv(out_dir / "pipeline_summary.csv", index=False)
    print(f"done: {len(rows)} images in {total:.2f}s ({total / len(rows) * 1000:.1f} ms/img) -> {out_dir}")
    return rows


if __name__ == "__main__":
    run_pipeline()
