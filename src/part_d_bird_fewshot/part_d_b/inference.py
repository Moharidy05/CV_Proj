# author: ahmed | stage: part_d_b | model: resnet18_arcface_proto
"""part d-b segmented bird few-shot inference api (ahmed)."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as f

from src.data.config import project_root
from src.data.preprocessing import fewshot_transforms, load_rgb
from src.part_d_bird_fewshot.part_d_b.model import bird_embedding_net

no_match_label = "no match"
default_ckpt_path = project_root / "checkpoints" / "part_d_b_ahmed_resnet18_segmented_best.pth"
_legacy_ckpt_path = project_root / "checkpoints" / "bird_fewshot_segmented_best.pth"
_eval_tf = fewshot_transforms(train=False)


def _to_pil(image):
    if isinstance(image, (str, Path)):
        return load_rgb(image)
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")


def load_segmented_encoder(checkpoint_path=None, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint_path is not None:
        ckpt_path = Path(checkpoint_path)
    else:
        ckpt_path = default_ckpt_path if default_ckpt_path.is_file() else _legacy_ckpt_path
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"part d-b checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = bird_embedding_net(
        arch=cfg.get("arch", "resnet18"),
        embed_dim=int(cfg.get("embed_dim", 512)),
        pretrained=False,
        dropout=float(cfg.get("dropout", 0.2)),
    )
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    model.no_match_thr = ckpt.get("no_match_thr") if isinstance(ckpt, dict) else None
    model.checkpoint_path = str(ckpt_path)
    model.config = cfg
    return model, device


def prepare_segmented_bird(image, seg_model=None, seg_device=None):
    pil = _to_pil(image)
    if seg_model is None:
        return pil, None
    from src.part_b_segmentation.inference import segment_image

    device = seg_device or next(seg_model.parameters()).device
    pred_mask, fg_pil, colored_mask = segment_image(seg_model, pil, device, parent_class="bird")
    return fg_pil, {"pred_mask": pred_mask, "foreground": fg_pil, "colored_mask": colored_mask}


@torch.no_grad()
def embed_segmented_birds(model, images, device, seg_model=None, seg_device=None):
    if model.training:
        raise RuntimeError("encoder must be in eval mode (use load_segmented_encoder)")
    embs = []
    seg_outputs = []
    for image in images:
        fg_pil, seg_out = prepare_segmented_bird(image, seg_model=seg_model, seg_device=seg_device)
        tensor = _eval_tf(fg_pil).unsqueeze(0).to(device)
        emb = model(tensor).float().cpu()
        embs.append(emb)
        seg_outputs.append(seg_out)
    return torch.cat(embs, dim=0), seg_outputs


def match_anchor_segmented(
    model,
    anchor,
    candidates,
    device,
    seg_model=None,
    seg_device=None,
    threshold="frozen",
    candidate_labels=None,
):
    if isinstance(candidates, (str, Path, Image.Image)):
        raise TypeError("candidates must be a list of images, not a single image")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("match_anchor_segmented needs at least one candidate image")
    if candidate_labels is not None:
        candidate_labels = list(candidate_labels)
        if len(candidate_labels) != len(candidates):
            raise ValueError("candidate_labels length must match candidates length")

    if threshold == "frozen":
        threshold = getattr(model, "no_match_thr", None)

    anchor_emb, anchor_seg = embed_segmented_birds(
        model, [anchor], device, seg_model=seg_model, seg_device=seg_device
    )
    cand_emb, cand_seg = embed_segmented_birds(
        model, candidates, device, seg_model=seg_model, seg_device=seg_device
    )
    sims = (cand_emb @ anchor_emb[0]).numpy()
    best_i = int(sims.argmax())
    labels = candidate_labels if candidate_labels is not None else [str(i) for i in range(len(candidates))]
    matched = threshold is None or float(sims[best_i]) >= float(threshold)

    return {
        "result": labels[best_i] if matched else no_match_label,
        "best_index": best_i if matched else None,
        "best_candidate": labels[best_i],
        "best_similarity": float(sims[best_i]),
        "similarities": [float(s) for s in sims],
        "threshold": float(threshold) if threshold is not None else None,
        "anchor_seg": anchor_seg[0],
        "candidate_segs": cand_seg,
    }


@torch.no_grad()
def build_segmented_prototypes(model, support, device, seg_model=None, seg_device=None):
    if not support:
        raise ValueError("support dictionary cannot be empty")
    labels = []
    protos = []
    for label, images in support.items():
        img_list = list(images)
        if not img_list:
            raise ValueError(f"support class {label} has no images")
        embs, _ = embed_segmented_birds(
            model, img_list, device, seg_model=seg_model, seg_device=seg_device
        )
        protos.append(f.normalize(embs.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0))
        labels.append(label)
    return labels, torch.stack(protos, dim=0)


def save_segmented_gallery(path, labels, prototypes, model=None):
    payload = {
        "labels": list(labels),
        "prototypes": prototypes.cpu(),
        "checkpoint": getattr(model, "checkpoint_path", None) if model is not None else None,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_segmented_gallery(path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    return list(data["labels"]), data["prototypes"]


def classify_segmented_bird(
    model,
    image,
    labels,
    prototypes,
    device,
    seg_model=None,
    seg_device=None,
    threshold=None,
    top_k=3,
):
    labels = list(labels)
    if len(prototypes) == 0 or len(labels) != len(prototypes):
        raise ValueError("labels and prototypes must have the same non-zero length")
    emb, seg_out = embed_segmented_birds(
        model, [image], device, seg_model=seg_model, seg_device=seg_device
    )
    protos = prototypes.to(device=emb.device, dtype=emb.dtype)
    sims = (protos @ emb[0]).numpy()
    order = np.argsort(-sims)
    best_i = int(order[0])
    matched = threshold is None or float(sims[best_i]) >= float(threshold)
    return {
        "label": labels[best_i] if matched else no_match_label,
        "similarity": float(sims[best_i]),
        "top_k": [(labels[int(i)], float(sims[int(i)])) for i in order[:top_k]],
        "seg": seg_out[0],
    }
