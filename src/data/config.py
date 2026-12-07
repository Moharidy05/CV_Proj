from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
raw_data_dir = project_root / "data" / "raw"
splits_dir = project_root / "splits"

seed = 42
val_ratio = 0.2

parent_classes = ("bird", "cat", "dog")
parent_to_idx = {name: i for i, name in enumerate(parent_classes)}
idx_to_parent = {i: name for i, name in enumerate(parent_classes)}

seg_class_map = {
    "background": 0,
    "bird": 1,
    "cat": 2,
    "dog": 3,
}

dir_aliases = {
    "bird": ("Bird", "Birds", "bird", "birds"),
    "cat": ("Cats", "Cat", "cats", "cat"),
    "dog": ("Dogs", "Dog", "dogs", "dog"),
}

img_size_cls = (224, 224)
img_size_seg = (256, 256)
img_size_det = (640, 640)
img_size_fewshot = (224, 224)

imagenet_mean = (0.485, 0.456, 0.406)
imagenet_std = (0.229, 0.224, 0.225)

image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_parent_dir(parent_name, base_dir=raw_data_dir):
    for alias in dir_aliases[parent_name]:
        p = base_dir / alias
        if p.is_dir():
            return p
    raise FileNotFoundError(f"missing folder for {parent_name} in {base_dir}")