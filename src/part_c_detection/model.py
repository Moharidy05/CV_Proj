"""Part C model: Faster R-CNN with a MobileNetV3-Large FPN backbone.

Starts from COCO-pretrained weights (allowed for Part C) and is fully
fine-tuned: the box predictor is replaced by a new 2-class head
(background, bird) and every conv/linear layer is trained on our bird boxes.

BatchNorm: torchvision builds the COCO model with FrozenBatchNorm2d (fixed
COCO statistics, no trainable BN parameters), but builds a weights=None model
with ordinary BatchNorm2d. build_detector() converts the weights=None model to
FrozenBatchNorm2d too, so training, checkpoint loading and inference all use
the same architecture and exactly the same state-dict keys.
"""
from torch import nn
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d

NUM_CLASSES = 2  # background + bird

# images are at most 500 px; 480/640 keeps memory low on a 4 GB GPU
MIN_SIZE = 480
MAX_SIZE = 640

# evaluation threshold: keep low-score boxes so the precision/recall curve (mAP)
# can be computed. This is NOT the crop threshold (see inference.py).
EVAL_SCORE_THRESH = 0.01
DETECTIONS_PER_IMG = 10  # one bird per image, so a few boxes per image is plenty

DEFAULT_MODEL_CONFIG = {
    "arch": "fasterrcnn_mobilenet_v3_large_fpn",
    "num_classes": NUM_CLASSES,
    "min_size": MIN_SIZE,
    "max_size": MAX_SIZE,
    "trainable_backbone_layers": 6,  # 6 = every backbone block is fine-tuned
    "score_thresh": EVAL_SCORE_THRESH,
    "detections_per_img": DETECTIONS_PER_IMG,
    "norm_layer": "FrozenBatchNorm2d",
}


def _freeze_batchnorm(module):
    """Replace every nn.BatchNorm2d with FrozenBatchNorm2d (same eps), in place."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
            frozen.weight.copy_(child.weight.detach())
            frozen.bias.copy_(child.bias.detach())
            frozen.running_mean.copy_(child.running_mean)
            frozen.running_var.copy_(child.running_var)
            setattr(module, name, frozen)
        else:
            _freeze_batchnorm(child)
    return module


def build_detector(pretrained=True, min_size=MIN_SIZE, max_size=MAX_SIZE, trainable_backbone_layers=6,
                   score_thresh=EVAL_SCORE_THRESH, detections_per_img=DETECTIONS_PER_IMG):
    """pretrained=True: COCO weights (for a new training run).
    pretrained=False: same architecture, random weights (only for loading our own checkpoint)."""
    if pretrained:
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
        )
    else:
        # used when loading our own checkpoint: no download needed. With no weights,
        # torchvision makes every backbone layer trainable (= trainable_backbone_layers 6)
        # and uses plain BatchNorm2d, which is converted to the frozen version below.
        if trainable_backbone_layers != 6:
            raise ValueError("pretrained=False only matches checkpoints trained with trainable_backbone_layers=6")
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=None,
            min_size=min_size,
            max_size=max_size,
        )
        _freeze_batchnorm(model)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

    model.roi_heads.score_thresh = score_thresh
    model.roi_heads.detections_per_img = detections_per_img

    if any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
        raise RuntimeError("unexpected trainable BatchNorm2d in detector")
    return model


def build_from_config(cfg, pretrained=False):
    """Rebuild the exact architecture a checkpoint was trained with."""
    cfg = {**DEFAULT_MODEL_CONFIG, **(cfg or {})}
    return build_detector(
        pretrained=pretrained,
        min_size=cfg["min_size"],
        max_size=cfg["max_size"],
        trainable_backbone_layers=cfg["trainable_backbone_layers"],
        score_thresh=cfg["score_thresh"],
        detections_per_img=cfg["detections_per_img"],
    )


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
