"""Part C data protocol "da_safe" (Option A: one detector for Part C and Part D-a).

The detector must never see a Part D-a validation image: not in training, not for
checkpoint selection, not for crop-threshold calibration. Every Part D-a validation image
is also in the Part C train or val split, so the Part C splits are reduced:

    role            source                                                     images
    train           part_c_detection_train.csv minus part_d_bird_fewshot_val   7,308 (156 species)
    selection       part_d_a_safe_detector/checkpoint_selection.csv              597
    calibration     part_d_a_safe_detector/crop_threshold_calibration.csv        613
    test            part_d_a_safe_detector/final_detector_test.csv               620
    novel_species   part_d_bird_fewshot_val.csv (39 species the detector never   2,293
                    saw; scored once, after checkpoint and threshold are frozen,
                    for reporting only)

The three subsets partition Part C val minus Part D-a val (see that folder's README).
Excluding the D-a val images removes their 39 species from detector training entirely.
check_protocol() re-verifies all of this every time a split is loaded.
"""
import hashlib

import pandas as pd

from src.data.config import project_root, splits_dir

PROTOCOL = "da_safe"
SAFE_DIR = splits_dir / "part_d_a_safe_detector"
DA_VAL_CSV = splits_dir / "part_d_bird_fewshot_val.csv"

ROLES = {
    "train": {"csv": splits_dir / "part_c_detection_train.csv", "exclude": DA_VAL_CSV},
    "selection": {"csv": SAFE_DIR / "checkpoint_selection.csv"},
    "calibration": {"csv": SAFE_DIR / "crop_threshold_calibration.csv"},
    "test": {"csv": SAFE_DIR / "final_detector_test.csv"},
    "novel_species": {"csv": DA_VAL_CSV},
}
# the approved allocation; a changed manifest must be a deliberate decision, not an accident
EXPECTED_COUNTS = {"train": 7308, "selection": 597, "calibration": 613, "test": 620, "novel_species": 2293}
DETECTOR_ROLES = ("train", "selection", "calibration", "test")  # roles that shape or report the detector


def _rel(path):
    return str(path.relative_to(project_root)).replace("\\", "/")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(role):
    """Rows of one role as a DataFrame (same columns as the split CSVs)."""
    spec = ROLES[role]
    df = pd.read_csv(spec["csv"])
    if "exclude" in spec:
        drop = set(pd.read_csv(spec["exclude"])["image_path"])
        df = df[~df["image_path"].isin(drop)]
    return df.reset_index(drop=True)


def check_protocol():
    """Raises if the manifests no longer satisfy the da_safe rules. Returns the role tables."""
    t = {r: load_split(r) for r in ROLES}
    da_val = t["novel_species"]
    da_val_imgs, da_val_species = set(da_val["image_path"]), set(da_val["subclass"])
    problems = []
    for role, n in EXPECTED_COUNTS.items():
        if len(t[role]) != n:
            problems.append(f"{role}: {len(t[role])} images, expected {n}")
        if t[role]["image_path"].duplicated().any():
            problems.append(f"{role}: duplicate image paths")
    for i, a in enumerate(DETECTOR_ROLES):
        if set(t[a]["image_path"]) & da_val_imgs:
            problems.append(f"{a} contains Part D-a validation images")
        for b in DETECTOR_ROLES[i + 1:]:
            if set(t[a]["image_path"]) & set(t[b]["image_path"]):
                problems.append(f"{a} and {b} share images")
    if set(t["train"]["subclass"]) & da_val_species:
        problems.append("train contains Part D-a validation species")
    if problems:
        raise RuntimeError("da_safe protocol violated: " + "; ".join(problems))
    return t


def split_info():
    """Manifest paths, hashes and counts, stored in run configs and evaluation outputs."""
    info = {"protocol": PROTOCOL, "roles": {}}
    for role, spec in ROLES.items():
        entry = {"csv": _rel(spec["csv"]), "sha256": sha256(spec["csv"]), "images": EXPECTED_COUNTS[role]}
        if "exclude" in spec:
            entry.update(exclude_csv=_rel(spec["exclude"]), exclude_sha256=sha256(spec["exclude"]))
        info["roles"][role] = entry
    return info


def verify_unchanged(saved_info):
    """Raises if any manifest differs from the hashes recorded when the run started."""
    now = split_info()
    for role, entry in saved_info["roles"].items():
        cur = now["roles"][role]
        if entry["sha256"] != cur["sha256"] or entry.get("exclude_sha256") != cur.get("exclude_sha256"):
            raise RuntimeError(f"split manifest for '{role}' changed since this run started")
