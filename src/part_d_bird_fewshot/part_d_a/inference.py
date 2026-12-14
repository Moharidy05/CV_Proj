"""Part D-a inference API for the Individual Test Script and the Integrated Test Pipeline.

    from src.part_d_bird_fewshot.part_d_a.inference import load_encoder, match_anchor, build_prototypes, classify
    from src.part_c_detection.inference import load_detector
    enc, device = load_encoder("outputs/part_d_a/runs/<run_id>/checkpoints/stage2_best.pth")
    det, det_device = load_detector()

    # Individual Test Script: anchor vs N images of unseen species -> best candidate or "no match"
    out = match_anchor(enc, "anchor.jpg", ["c1.jpg", "c2.jpg", ...], device, detector=det)

    # Integrated pipeline: detected crop vs support prototypes
    labels, protos = build_prototypes(enc, {"Blue_Jay": [img1, img2], ...}, device, detector=det)
    res = classify(enc, bird_crop, labels, protos, device)

Inputs may be file paths, PIL images or RGB arrays. With detector=..., every image is first
cropped by the Part C detector (crop_detected_bird, frozen threshold), exactly as the training
crops were made; pass detector=None only for images that are already detected crops.
Images are embedded one at a time, like the crops, so results do not depend on batch contents.

Defaults: load_encoder() with no argument loads DEFAULT_CKPT (the final run's stage2_best.pth)
and its frozen threshold DEFAULT_NO_MATCH_THR = 0.355, checked against no_match_threshold.json.

"no match": answered when the best cosine similarity is below the threshold frozen on
val_internal (eval/<checkpoint>/no_match_threshold.json, picked up by load_encoder). The threshold
was calibrated for single anchor-vs-candidate images; classify() applies no threshold unless one
is passed, because prototype similarities are averaged and behave differently.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.config import project_root
from src.data.preprocessing import load_rgb
from src.part_d_bird_fewshot.part_d_a.data import eval_transform
from src.part_d_bird_fewshot.part_d_a.model import build_encoder

NO_MATCH = "no match"
DEFAULT_CKPT = "outputs/part_d_a/runs/20261213-231635_scratch-r18/checkpoints/stage2_best.pth"
# frozen on val_internal (eval/stage2_best/no_match_threshold.json); never tuned on val_official
DEFAULT_NO_MATCH_THR = 0.355


def find_no_match_threshold(checkpoint_path):
    p = Path(checkpoint_path)
    f = p.parent.parent / "eval" / p.stem / "no_match_threshold.json"
    if f.is_file():
        with open(f) as fh:
            return float(json.load(fh)["no_match_thr"])
    return None


def load_encoder(checkpoint_path=None, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = checkpoint_path or DEFAULT_CKPT
    if path is None:
        raise ValueError("no Part D-a checkpoint given and DEFAULT_CKPT is not set yet")
    path = Path(path)
    path = (path if path.is_absolute() else project_root / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Part D-a checkpoint not found: {path}")
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != "part_da_run_v1":
        raise RuntimeError(f"{path} is not a Part D-a run checkpoint")
    enc = build_encoder()  # from-scratch architecture; weights only from our own checkpoint
    enc.load_state_dict(ck["encoder_state_dict"], strict=True)
    enc.to(device).eval()
    thr = find_no_match_threshold(path)
    if path == (project_root / DEFAULT_CKPT).resolve():
        if thr is None:  # eval folder not shipped with the checkpoint: use the recorded frozen value
            thr = DEFAULT_NO_MATCH_THR
        elif abs(thr - DEFAULT_NO_MATCH_THR) > 1e-9:
            raise RuntimeError(f"no_match_threshold.json says {thr}, DEFAULT_NO_MATCH_THR says "
                               f"{DEFAULT_NO_MATCH_THR}: the frozen threshold must not change")
    enc.no_match_thr = thr
    enc.checkpoint_path = str(path)
    enc.run_id, enc.stage, enc.epoch = ck["run_id"], ck["stage"], ck["epoch"]
    return enc, device


def _to_pil(image):
    if isinstance(image, (str, Path)):
        return load_rgb(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(np.asarray(image).astype(np.uint8)).convert("RGB")


def prepare(image, detector=None, det_device=None):
    """(bird image to embed, Part C detection dict or None)."""
    pil = _to_pil(image)
    if detector is None:
        return pil, None
    from src.part_c_detection.inference import crop_detected_bird
    crop, det = crop_detected_bird(detector, pil, det_device or next(detector.parameters()).device)
    return crop, det


_TF = eval_transform()


@torch.no_grad()
def embed(encoder, images, device, detector=None, det_device=None):
    """Unit-length (N, 512) embeddings, one image at a time; also returns the detections."""
    if encoder.training:
        raise RuntimeError("encoder must be in eval mode (use load_encoder)")
    embs, dets = [], []
    for im in images:
        crop, det = prepare(im, detector, det_device)
        embs.append(encoder(_TF(crop).unsqueeze(0).to(device)).float().cpu())
        dets.append(det)
    return torch.cat(embs), dets


def match_anchor(encoder, anchor, candidates, device, detector=None, det_device=None, thr="frozen",
                 candidate_labels=None):
    """Individual Test Script: which candidate is the anchor's species, or "no match".

    thr="frozen" uses the val_internal-calibrated threshold; None disables "no match"."""
    if isinstance(candidates, (str, Path, Image.Image)):
        raise TypeError("candidates must be a list of images, not a single image")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("match_anchor needs at least one candidate image")
    if candidate_labels is not None:
        candidate_labels = list(candidate_labels)
        if len(candidate_labels) != len(candidates):
            raise ValueError(f"{len(candidate_labels)} candidate_labels for {len(candidates)} candidates")
    if thr == "frozen":
        thr = encoder.no_match_thr
        if thr is None:
            raise RuntimeError("no frozen no-match threshold for this checkpoint: run "
                               "`python -m src.part_d_bird_fewshot.part_d_a.evaluate --split val_internal` first")
    a_emb, a_det = embed(encoder, [anchor], device, detector, det_device)
    c_emb, c_det = embed(encoder, candidates, device, detector, det_device)
    sims = (c_emb @ a_emb[0]).numpy()
    best = int(sims.argmax())
    labels = candidate_labels if candidate_labels is not None else [str(i) for i in range(len(candidates))]
    matched = thr is None or sims[best] >= thr
    return {"result": labels[best] if matched else NO_MATCH, "best_index": best if matched else None,
            "best_candidate": labels[best], "best_similarity": float(sims[best]),
            "similarities": [float(s) for s in sims], "threshold": thr,
            "anchor_detection": a_det[0], "candidate_detections": c_det}


@torch.no_grad()
def build_prototypes(encoder, support, device, detector=None, det_device=None):
    """support: {label: [images]} -> (labels, (L, 512) unit-length prototypes)."""
    if not support:
        raise ValueError("build_prototypes needs at least one class in support")
    support = {label: list(images) for label, images in support.items()}
    empty = [label for label, images in support.items() if not images]
    if empty:
        raise ValueError(f"support classes without images: {empty}")
    labels, protos = [], []
    for label, images in support.items():
        emb, _ = embed(encoder, images, device, detector, det_device)
        protos.append(torch.nn.functional.normalize(emb.mean(0), dim=0))
        labels.append(label)
    return labels, torch.stack(protos)


def save_gallery(path, labels, protos, encoder):
    torch.save({"labels": labels, "prototypes": protos, "checkpoint": encoder.checkpoint_path}, path)


def load_gallery(path):
    g = torch.load(path, map_location="cpu", weights_only=False)
    return g["labels"], g["prototypes"]


def classify(encoder, image, labels, protos, device, detector=None, det_device=None, thr=None, top_k=3):
    """Integrated pipeline: nearest prototype for one (detected) bird; "no match" only if thr is given."""
    labels = list(labels)
    if len(protos) == 0 or len(labels) != len(protos):
        raise ValueError(f"{len(labels)} labels for {len(protos)} prototypes (need the same number, at least 1)")
    emb, det = embed(encoder, [image], device, detector, det_device)
    protos = protos.to(device=emb.device, dtype=emb.dtype)  # e.g. a gallery kept on the GPU
    sims = (protos @ emb[0]).numpy()
    order = np.argsort(-sims)
    best = int(order[0])
    label = labels[best] if thr is None or sims[best] >= thr else NO_MATCH
    return {"label": label, "similarity": float(sims[best]),
            "top_k": [(labels[i], float(sims[i])) for i in order[:top_k]], "detection": det[0]}
