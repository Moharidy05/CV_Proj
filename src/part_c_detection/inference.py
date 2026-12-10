"""Part C inference API for the integrated pipeline, the individual test and Part D-a.

    from src.part_c_detection.inference import load_detector, detect_bird, crop_detected_bird, draw_detection
    det_model, device = load_detector()                      # final da_safe detector (DEFAULT_CKPT)
    det = detect_bird(det_model, "some_bird.jpg", device)   # {"box", "score", "found", "weak"}
    crop, det = crop_detected_bird(det_model, "some_bird.jpg", device)
    vis = draw_detection("some_bird.jpg", det)               # PIL image to save

All boxes are [x1, y1, x2, y2] in ORIGINAL image pixels, clipped to the image.

Two different thresholds, kept separate on purpose:
  * evaluation: the model keeps every box with score >= 0.01 (model.EVAL_SCORE_THRESH) so
    mAP sees the full precision/recall curve. detect_bird() returns the top-1 of those.
  * cropping: crop_detected_bird() only crops a detection whose score >= the crop threshold;
    otherwise it falls back to the full image. The crop threshold is chosen on the da_safe
    calibration subset by `python -m src.part_c_detection.evaluate --split calibration`
    (eval/<ckpt>/crop_threshold.json in the run folder) and is picked up automatically by
    load_detector().
"""
import json
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.transforms import functional as tf

from src.data.config import project_root
from src.data.preprocessing import crop_bird, load_rgb
from src.part_c_detection.model import build_from_config

# final Part C detector: da_safe protocol, epoch 10 (never saw a Part D-a validation image).
# Its frozen crop threshold is read from <run_dir>/eval/best/crop_threshold.json.
DEFAULT_CKPT = project_root / "outputs" / "part_c" / "runs" / "20261210-033950_da-safe-e10" / "checkpoints" / "best.pth"
# first (baseline) run, 3 epochs on the original Part C split; kept for comparison only
BASELINE_CKPT = project_root / "checkpoints" / "part_c_detector_best.pth"
LOW_SCORE = 0.5  # informational "weak" flag only; it is NOT the crop threshold

GT_COLOR = (255, 40, 40)     # red   = ground truth
PRED_COLOR = (40, 255, 40)   # green = prediction


def find_crop_threshold(checkpoint_path):
    """Validation-derived crop threshold for a run checkpoint, or None if not calibrated."""
    ckpt_path = Path(checkpoint_path)
    candidate = ckpt_path.parent.parent / "eval" / ckpt_path.stem / "crop_threshold.json"
    if candidate.is_file():
        with open(candidate) as f:
            return float(json.load(f)["crop_score_thr"])
    return None


def load_detector(checkpoint_path=None, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CKPT
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    # new checkpoints store the model config; the baseline checkpoint used the defaults
    model_cfg = ckpt.get("config", {}).get("model") if isinstance(ckpt, dict) else None
    model = build_from_config(model_cfg, pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    model.crop_score_thr = find_crop_threshold(ckpt_path)
    model.checkpoint_path = str(ckpt_path)
    return model, device


def _to_pil(image):
    if isinstance(image, (str, Path)):
        return load_rgb(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(np.asarray(image).astype(np.uint8)).convert("RGB")


def clip_pred_box(box, w, h):
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = min(max(x1, 0.0), float(w)), min(max(x2, 0.0), float(w))
    y1, y2 = min(max(y1, 0.0), float(h)), min(max(y2, 0.0), float(h))
    return [x1, y1, x2, y2]


@torch.no_grad()
def detect_bird(model, image, device):
    """Returns the single best bird box (each image contains one bird)."""
    if model.training:
        raise RuntimeError("detect_bird needs the model in eval mode (use load_detector)")
    pil = _to_pil(image)
    w, h = pil.size
    out = model([tf.to_tensor(pil).to(device)])[0]

    if len(out["boxes"]) > 0:
        best = int(torch.argmax(out["scores"]))
        score = float(out["scores"][best])
        box = clip_pred_box(out["boxes"][best].tolist(), w, h)
        if box[2] - box[0] >= 1.0 and box[3] - box[1] >= 1.0:
            return {"box": box, "score": score, "found": True, "weak": score < LOW_SCORE}

    # no usable box: report it instead of hiding it; callers fall back to the full image
    return {"box": [0.0, 0.0, float(w), float(h)], "score": 0.0, "found": False, "weak": True}


def crop_detected_bird(model, image, device, pad=0.05, score_thr=None):
    """Crop the detected bird. score_thr defaults to the run's validation-calibrated crop
    threshold; detections below it (or none at all) fall back to the full image.
    det gets two extra keys: "accepted" (bool) and "crop_box" (region actually returned)."""
    pil = _to_pil(image)
    w, h = pil.size
    det = detect_bird(model, pil, device)

    if score_thr is None:
        score_thr = getattr(model, "crop_score_thr", None)
    if score_thr is None:
        warnings.warn("no validation-calibrated crop threshold for this checkpoint; "
                      "accepting any detection (run src.part_c_detection.evaluate first)", stacklevel=2)
        score_thr = 0.0

    det["accepted"] = bool(det["found"] and det["score"] >= score_thr)
    if det["accepted"]:
        crop = crop_bird(pil, det["box"], pad=pad)
        det["crop_box"] = [float(v) for v in _padded_region(det["box"], w, h, pad)]
    else:
        crop = pil
        det["crop_box"] = [0.0, 0.0, float(w), float(h)]
    return crop, det


def _padded_region(box, w, h, pad):
    # mirrors src.data.preprocessing.crop_bird so the recorded crop box is exact
    x1, y1, x2, y2 = box
    px, py = max(1.0, x2 - x1) * pad, max(1.0, y2 - y1) * pad
    left, top = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    right, bottom = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    if right <= left or bottom <= top:
        return 0, 0, w, h
    return left, top, right, bottom


def draw_detection(image, det, gt_box=None, width=3, caption=None):
    """Green = predicted box with score, red = ground truth (optional, tagged "GT").
    caption: optional text (run id, epoch, sample) drawn on a strip under the image."""
    vis = _to_pil(image).copy()
    draw = ImageDraw.Draw(vis)
    if gt_box is not None:
        gx1, gy1, gx2, gy2 = gt_box
        draw.rectangle(gt_box, outline=GT_COLOR, width=width)
        ty = min(max(0, gy2 - 16), vis.height - 16)
        draw.rectangle([gx1, ty, gx1 + 20, ty + 16], fill=GT_COLOR)
        draw.text((gx1 + 2, ty + 1), "GT", fill=(255, 255, 255))
    if det["found"]:
        x1, y1, x2, y2 = det["box"]
        draw.rectangle([x1, y1, x2, y2], outline=PRED_COLOR, width=width)
        label = f"bird {det['score']:.2f}"
        tw = 8 * len(label)
        draw.rectangle([x1, max(0, y1 - 16), x1 + tw, max(16, y1)], fill=PRED_COLOR)
        draw.text((x1 + 2, max(0, y1 - 15)), label, fill=(0, 0, 0))
    else:
        draw.text((5, 5), "no bird detected", fill=GT_COLOR)

    if caption is None and gt_box is None:
        return vis
    lines = [caption] if caption else []
    if gt_box is not None:
        lines.append("green = prediction (score)   red = ground truth (GT)")
    strip_h = 14 * len(lines) + 6
    canvas = Image.new("RGB", (vis.width, vis.height + strip_h), (0, 0, 0))
    canvas.paste(vis, (0, 0))
    d = ImageDraw.Draw(canvas)
    for k, line in enumerate(lines):
        d.text((4, vis.height + 3 + 14 * k), line, fill=(255, 255, 255))
    return canvas
