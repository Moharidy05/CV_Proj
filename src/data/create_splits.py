import json
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.data.config import (
    get_parent_dir,
    image_exts,
    parent_classes,
    parent_to_idx,
    raw_data_dir,
    seed,
    splits_dir,
    val_ratio,
)


def find_match(folder, stem):
    if not folder.is_dir():
        return None
    for p in folder.iterdir():
        if p.is_file() and p.stem == stem:
            return p
    return None


def parse_bbox_xyxy(bbox_path, img_w, img_h):
    if bbox_path is None or not bbox_path.is_file():
        return ""

    ext = bbox_path.suffix.lower()
    if ext == ".xml":
        root = ET.parse(bbox_path).getroot()
        box = root.find(".//bndbox")
        if box is None:
            return ""
        vals = [
            float(box.find("xmin").text),
            float(box.find("ymin").text),
            float(box.find("xmax").text),
            float(box.find("ymax").text),
        ]
        return ",".join(f"{v:.2f}" for v in vals)

    # handles text files: either "x1 y1 x2 y2" or yolo "cls cx cy w h"
    line = bbox_path.read_text(encoding="utf-8").strip().splitlines()[0]
    nums = [float(x) for x in line.replace(",", " ").split()]

    if len(nums) == 5:
        _, cx, cy, bw, bh = nums
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
    elif len(nums) == 4:
        x1, y1, x2, y2 = nums
        if max(nums) <= 1.0:
            x1, x2 = x1 * img_w, x2 * img_w
            y1, y2 = y1 * img_h, y2 * img_h
    else:
        return ""

    return f"{x1:.2f},{y1:.2f},{x2:.2f},{y2:.2f}"


def scan_dataset(base_dir=raw_data_dir):
    rows = []

    for parent in parent_classes:
        parent_dir = get_parent_dir(parent, base_dir)
        imgs_dir = parent_dir / "images"
        masks_dir = parent_dir / "masks"
        bboxes_dir = parent_dir / "bboxes"

        for sub_dir in sorted(p for p in imgs_dir.iterdir() if p.is_dir()):
            sub = sub_dir.name
            for img_path in sorted(sub_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in image_exts:
                    continue

                with Image.open(img_path) as im:
                    w, h = im.size

                mask_path = find_match(masks_dir / sub, img_path.stem)
                bbox_path = find_match(bboxes_dir / sub, img_path.stem) if parent == "bird" else None
                bbox_str = parse_bbox_xyxy(bbox_path, w, h)

                rows.append({
                    "image_path": str(img_path.relative_to(base_dir)),
                    "mask_path": str(mask_path.relative_to(base_dir)) if mask_path else "",
                    "bbox_path": str(bbox_path.relative_to(base_dir)) if bbox_path else "",
                    "bbox_xyxy": bbox_str,
                    "width": w,
                    "height": h,
                    "parent_class": parent,
                    "parent_idx": parent_to_idx[parent],
                    "subclass": sub,
                    "stratify_key": f"{parent}__{sub}",
                })

    return pd.DataFrame(rows)


def stratified_split(df, col):
    counts = df[col].value_counts()
    rare = counts[counts < 2].index

    rare_df = df[df[col].isin(rare)]
    common_df = df[~df[col].isin(rare)]

    tr, va = train_test_split(
        common_df,
        test_size=val_ratio,
        random_state=seed,
        stratify=common_df[col],
    )
    if not rare_df.empty:
        tr = pd.concat([tr, rare_df], ignore_index=True)

    return tr.reset_index(drop=True), va.reset_index(drop=True)


def disjoint_class_split(df, col):
    # keeps val species unseen during training so few-shot eval mirrors the test script
    classes = np.array(sorted(df[col].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(classes)

    n_val = max(1, int(round(len(classes) * val_ratio)))
    val_classes = set(classes[:n_val])

    va = df[df[col].isin(val_classes)].reset_index(drop=True)
    tr = df[~df[col].isin(val_classes)].reset_index(drop=True)
    return tr, va


def save_pair(tr, va, name, out_dir):
    tr.to_csv(out_dir / f"{name}_train.csv", index=False)
    va.to_csv(out_dir / f"{name}_val.csv", index=False)


def main():
    splits_dir.mkdir(parents=True, exist_ok=True)
    df = scan_dataset()

    # shared master split prevents leakage across parts a, b, c, and e
    tr_all, va_all = stratified_split(df, "stratify_key")
    save_pair(tr_all, va_all, "part_a_classification", splits_dir)

    seg_tr = tr_all[tr_all["mask_path"] != ""].reset_index(drop=True)
    seg_va = va_all[va_all["mask_path"] != ""].reset_index(drop=True)
    save_pair(seg_tr, seg_va, "part_b_segmentation", splits_dir)

    det_tr = tr_all[(tr_all["parent_class"] == "bird") & (tr_all["bbox_xyxy"] != "")].reset_index(drop=True)
    det_va = va_all[(va_all["parent_class"] == "bird") & (va_all["bbox_xyxy"] != "")].reset_index(drop=True)
    save_pair(det_tr, det_va, "part_c_detection", splits_dir)

    birds = df[df["parent_class"] == "bird"].reset_index(drop=True)
    fs_tr, fs_va = disjoint_class_split(birds, "subclass")
    save_pair(fs_tr, fs_va, "part_d_bird_fewshot", splits_dir)

    pet_tr = tr_all[tr_all["parent_class"].isin(["cat", "dog"])].reset_index(drop=True)
    pet_va = va_all[va_all["parent_class"].isin(["cat", "dog"])].reset_index(drop=True)
    save_pair(pet_tr, pet_va, "part_e_pet_recognition", splits_dir)

    summary = {
        "seed": seed,
        "val_ratio": val_ratio,
        "total_images": len(df),
        "part_a_classification": {"train": len(tr_all), "val": len(va_all)},
        "part_b_segmentation": {"train": len(seg_tr), "val": len(seg_va)},
        "part_c_detection": {"train": len(det_tr), "val": len(det_va)},
        "part_d_bird_fewshot": {
            "train_images": len(fs_tr),
            "val_images": len(fs_va),
            "train_classes": int(fs_tr["subclass"].nunique()),
            "val_classes": int(fs_va["subclass"].nunique()),
        },
        "part_e_pet_recognition": {"train": len(pet_tr), "val": len(pet_va)},
    }

    with open(splits_dir / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()