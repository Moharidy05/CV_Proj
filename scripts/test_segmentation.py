import argparse
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data.config import raw_data_dir, splits_dir
from src.part_b_segmentation.inference import load_segmentation_model, segment_image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=None)
    p.add_argument("--parent", default=None)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()

    if args.image:
        img_path = Path(args.image)
        parent = args.parent
    else:
        df = pd.read_csv(splits_dir / "part_b_segmentation_val.csv")
        row = df.iloc[args.index]
        img_path = raw_data_dir / str(row["image_path"]).replace("\\", "/")
        parent = args.parent or str(row["parent_class"])

    ckpt = root / "checkpoints" / "part_b_yousef_resnet34_unet_best.pth"
    model, device = load_segmentation_model(checkpoint_path=ckpt)
    mask, fg, color_mask = segment_image(model, img_path, device, parent_class=parent)

    out_dir = root / "outputs" / "segmentation_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem
    fg.save(out_dir / f"{stem}_segmented.png")
    color_mask.save(out_dir / f"{stem}_mask.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(fg)
    axes[0].set_title(f"segmented ({parent or 'all'})")
    axes[0].axis("off")
    axes[1].imshow(color_mask)
    axes[1].set_title("predicted mask")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / f"{stem}_comparison.png", dpi=150)
    plt.close(fig)

    print(f"device: {device} | image: {img_path.name} | classes: {sorted(set(mask.flatten().tolist()))}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
