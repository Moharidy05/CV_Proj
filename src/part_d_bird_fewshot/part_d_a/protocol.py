"""Part D-a data protocol: which detected-bird crops each step may touch.

All inputs are the crops made by the final Part C detector (run 20261210-033950_da-safe-e10,
da_safe protocol, frozen crop threshold 0.0), listed in its detected_crops.csv.

    role           source                                               species  images
    train_base     part_d_bird_fewshot_train.csv, 130 species            130     7,613
    val_internal   part_d_bird_fewshot_train.csv, the other 26 species    26     1,525
    val_official   part_d_bird_fewshot_val.csv (all of it)                39     2,293

The 156 training species are split with seed 42: sort the species names, take
numpy.random.default_rng(42).permutation, the first 26 go to val_internal.

  * train_base    gradient updates (stage 1 and stage 2)
  * val_internal  checkpoint selection (both stages) and "no match" threshold calibration
  * val_official  one final evaluation only, after the checkpoint and threshold are frozen;
                  never loaded by train.py

check_protocol() re-verifies counts, species/image disjointness, crop files, crop provenance
and Part C leakage flags every time the roles are loaded.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.config import project_root, seed as default_seed, splits_dir

PROTOCOL = "da_fewshot_v1"
CROPS_RUN_ID = "20261210-033950_da-safe-e10"
CROPS_CSV = project_root / "outputs" / "part_c" / "runs" / CROPS_RUN_ID / "fewshot_crops" / "detected_crops.csv"
TRAIN_CSV = splits_dir / "part_d_bird_fewshot_train.csv"
VAL_CSV = splits_dir / "part_d_bird_fewshot_val.csv"

N_VAL_INTERNAL_SPECIES = 26
ROLES = ("train_base", "val_internal", "val_official")
TRAINING_ROLES = ("train_base", "val_internal")  # the only roles train.py may load
EXPECTED = {  # (species, images); a change must be a deliberate decision
    "train_base": (130, 7613),
    "val_internal": (26, 1525),
    "val_official": (39, 2293),
}


def _rel(path):
    return str(path.relative_to(project_root)).replace("\\", "/")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def species_split(train_species, seed=default_seed, n_val=N_VAL_INTERNAL_SPECIES):
    sp = np.array(sorted(set(train_species)))
    perm = np.random.default_rng(seed).permutation(len(sp))
    val_internal = sorted(sp[perm[:n_val]].tolist())
    train_base = sorted(sp[perm[n_val:]].tolist())
    return train_base, val_internal


def _crop_table():
    crops = pd.read_csv(CROPS_CSV)
    crops["crop_file"] = [str(p) if Path(p).is_absolute() else str(project_root / p) for p in crops["crop_path"]]
    return crops


def load_roles(roles=ROLES, check_files=True):
    """{role: DataFrame(image_path, subclass, crop_path, crop_file, score, iou_with_gt, ...)}.
    Checks the whole protocol first; only the requested roles are returned."""
    tables = check_protocol(check_files=check_files)
    return {r: tables[r] for r in roles}


def check_protocol(check_files=True):
    """Raises if any rule is broken. Returns all role tables."""
    dt, dv = pd.read_csv(TRAIN_CSV), pd.read_csv(VAL_CSV)
    crops = _crop_table()
    problems = []

    if set(crops["detector_protocol"].astype(str)) != {"da_safe"}:
        problems.append("crops not made by a da_safe detector")
    if set(crops["detector_run_id"].astype(str)) != {CROPS_RUN_ID}:
        problems.append(f"crops not made by run {CROPS_RUN_ID}")
    if crops["image_path"].duplicated().any():
        problems.append("duplicate images in the crops manifest")

    by_img = crops.set_index("image_path")
    train_base_sp, val_internal_sp = species_split(dt["subclass"])
    src = {
        "train_base": (dt[dt["subclass"].isin(train_base_sp)], "train"),
        "val_internal": (dt[dt["subclass"].isin(val_internal_sp)], "train"),
        "val_official": (dv, "val"),
    }
    tables = {}
    for role, (rows, split) in src.items():
        missing = set(rows["image_path"]) - set(by_img.index)
        if missing:
            problems.append(f"{role}: {len(missing)} images have no crop")
            continue
        t = by_img.loc[rows["image_path"]].reset_index()
        if (t["split"] != split).any():
            problems.append(f"{role}: crops manifest split differs from the D-a split")
        if (t["subclass"].values != rows["subclass"].values).any():
            problems.append(f"{role}: species labels differ between split and crops manifest")
        n_sp, n_img = EXPECTED[role]
        if t["subclass"].nunique() != n_sp or len(t) != n_img:
            problems.append(f"{role}: {t['subclass'].nunique()} species / {len(t)} images, expected {n_sp} / {n_img}")
        tables[role] = t.reset_index(drop=True)

    if len(tables) == 3:
        for i, a in enumerate(ROLES):
            for b in ROLES[i + 1:]:
                if set(tables[a]["subclass"]) & set(tables[b]["subclass"]):
                    problems.append(f"{a} and {b} share species")
                if set(tables[a]["image_path"]) & set(tables[b]["image_path"]):
                    problems.append(f"{a} and {b} share images")
        if tables["val_official"]["detector_trained_on_it"].astype(bool).any():
            problems.append("val_official crops come from images the detector trained on")
        if check_files:
            for role, t in tables.items():
                gone = [p for p in t["crop_file"] if not Path(p).is_file()]
                if gone:
                    problems.append(f"{role}: {len(gone)} crop files missing")
    if problems:
        raise RuntimeError(f"{PROTOCOL} protocol violated: " + "; ".join(problems))
    return tables


def protocol_info():
    """Manifest hashes, the species split and counts; stored in run configs and eval outputs."""
    dt = pd.read_csv(TRAIN_CSV)
    train_base_sp, val_internal_sp = species_split(dt["subclass"])
    return {
        "protocol": PROTOCOL,
        "seed": default_seed,
        "manifests": {
            "train_csv": {"path": _rel(TRAIN_CSV), "sha256": sha256(TRAIN_CSV)},
            "val_csv": {"path": _rel(VAL_CSV), "sha256": sha256(VAL_CSV)},
            "crops_csv": {"path": _rel(CROPS_CSV), "sha256": sha256(CROPS_CSV)},
        },
        "crops_detector_run": CROPS_RUN_ID,
        "counts": {r: {"species": s, "images": n} for r, (s, n) in EXPECTED.items()},
        "val_internal_species": val_internal_sp,
        "train_base_species_sha256": hashlib.sha256("\n".join(train_base_sp).encode()).hexdigest(),
    }


def verify_unchanged(saved_info):
    now = protocol_info()
    for key, entry in saved_info["manifests"].items():
        if entry["sha256"] != now["manifests"][key]["sha256"]:
            raise RuntimeError(f"manifest {entry['path']} changed since this run started")
    if saved_info["val_internal_species"] != now["val_internal_species"]:
        raise RuntimeError("the train_base / val_internal species split changed")
