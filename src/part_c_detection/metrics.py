"""Detection metrics for a single class with one ground-truth box per image.

- AP at one IoU threshold: COCO-style, 101-point interpolated precision/recall
- mAP@0.5 and mAP@0.5:0.95 (mean over thresholds 0.50, 0.55, ..., 0.95)
- top-1 metrics: mean IoU of the best-scoring box, and % of images with IoU >= 0.5
- precision / recall / F1 at IoU 0.5 for boxes with score >= REPORT_SCORE_THR
- crop_threshold_sweep: used by evaluate.py to pick the crop threshold on validation data

The AP code is unchanged from the first (baseline) run so mAP stays comparable across runs.
"""
import numpy as np
import torch
from torchvision.ops import box_iou

# score cut-off used only for the precision/recall/F1 report (mAP uses every box)
REPORT_SCORE_THR = 0.5


def average_precision(preds, gts, iou_thr):
    """preds: list of (boxes[N,4], scores[N]) per image. gts: list of boxes[1,4]."""
    scores, is_tp = [], []
    for (boxes, sc), gt in zip(preds, gts):
        if len(boxes) == 0:
            continue
        order = torch.argsort(sc, descending=True)
        boxes, sc = boxes[order], sc[order]
        ious = box_iou(boxes, gt)[:, 0]
        matched = False
        for iou, s in zip(ious.tolist(), sc.tolist()):
            # only the first (highest-score) box that hits the bird counts as TP;
            # extra boxes on the same bird are duplicates -> false positives
            hit = (iou >= iou_thr) and not matched
            matched = matched or hit
            scores.append(s)
            is_tp.append(1 if hit else 0)

    n_gt = len(gts)
    if n_gt == 0 or not scores:
        return 0.0

    order = np.argsort(-np.array(scores))
    tp = np.array(is_tp)[order]
    fp = 1 - tp
    tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # make precision monotonically decreasing, then sample at 101 recall points
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(recall, r, side="left")
        ap += precision[idx] if idx < len(precision) else 0.0
    return ap / 101


def precision_recall_at(preds, gts, score_thr, iou_thr=0.5):
    """All boxes with score >= score_thr. Per image the highest-scoring box that hits the
    bird is a TP; every other kept box is an FP; an image with no hit is an FN."""
    tp = fp = 0
    for (boxes, sc), gt in zip(preds, gts):
        keep = sc >= score_thr
        boxes, sc = boxes[keep], sc[keep]
        if len(boxes) == 0:
            continue
        order = torch.argsort(sc, descending=True)
        ious = box_iou(boxes[order], gt)[:, 0]
        hits = int((ious >= iou_thr).any())
        tp += hits
        fp += len(boxes) - hits
    n_gt = len(gts)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "fn": n_gt - tp, "precision": precision, "recall": recall, "f1": f1}


def top1(preds):
    """(box, score) of the best-scoring detection per image, or (None, 0.0)."""
    out = []
    for boxes, sc in preds:
        if len(boxes) == 0:
            out.append((None, 0.0))
        else:
            b = int(torch.argmax(sc))
            out.append((boxes[b], float(sc[b])))
    return out


def crop_threshold_sweep(preds, gts, sizes, thresholds):
    """Simulates the crop rule for each threshold: if the top-1 score >= thr, crop the
    detected box, otherwise fall back to the full image. Reports how well the region that
    would actually be cropped covers the ground-truth bird (IoU with the GT box)."""
    best = top1(preds)
    rows = []
    for thr in thresholds:
        used_ious, kept_ious = [], []
        for (box, score), gt, (w, h) in zip(best, gts, sizes):
            if box is not None and score >= thr:
                iou = box_iou(box[None], gt).item()
                kept_ious.append(iou)
            else:
                iou = box_iou(torch.tensor([[0.0, 0.0, float(w), float(h)]]), gt).item()
            used_ious.append(iou)
        used_ious, kept_ious = np.array(used_ious), np.array(kept_ious)
        rows.append({
            "score_thr": float(thr),
            "kept_frac": float(len(kept_ious) / max(len(gts), 1)),
            "kept_acc_iou50": float((kept_ious >= 0.5).mean()) if len(kept_ious) else 0.0,
            "used_mean_iou": float(used_ious.mean()) if len(used_ious) else 0.0,
            "used_acc_iou50": float((used_ious >= 0.5).mean()) if len(used_ious) else 0.0,
        })
    return rows


def evaluate_detections(preds, gts):
    thresholds = np.arange(0.5, 0.96, 0.05)
    aps = [average_precision(preds, gts, t) for t in thresholds]
    pr = precision_recall_at(preds, gts, REPORT_SCORE_THR, iou_thr=0.5)
    pr_all = precision_recall_at(preds, gts, 0.0, iou_thr=0.5)

    top1_ious = []
    for (boxes, sc), gt in zip(preds, gts):
        if len(boxes) == 0:
            top1_ious.append(0.0)
        else:
            best = int(torch.argmax(sc))
            top1_ious.append(box_iou(boxes[best:best + 1], gt).item())
    top1_ious = np.array(top1_ious)

    return {
        "map50": float(aps[0]),
        "map75": float(aps[5]),
        "map50_95": float(np.mean(aps)),
        "top1_mean_iou": float(top1_ious.mean()) if len(top1_ious) else 0.0,
        "top1_acc_iou50": float((top1_ious >= 0.5).mean()) if len(top1_ious) else 0.0,
        "no_detection_rate": float(np.mean([len(b) == 0 for b, _ in preds])) if preds else 0.0,
        "precision_iou50_s50": pr["precision"],
        "recall_iou50_s50": pr["recall"],
        "f1_iou50_s50": pr["f1"],
        "max_recall_iou50": pr_all["recall"],  # every box the model keeps (score >= 0.01)
    }
