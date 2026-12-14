"""Part D-a model: ResNet-18 trained FROM SCRATCH, 512-d L2-normalised embedding.

No pretrained backbone, checkpoint or feature extractor is used anywhere:
  * torchvision.models.resnet18(weights=None) -> random Kaiming initialisation;
  * build_encoder() blocks every torchvision/torch.hub weight download while it runs, so
    a pretrained load would raise instead of silently succeeding;
  * verify_from_scratch() checks the fresh model's fingerprint (all BatchNorm running
    means 0, variances 1, no batches tracked, which no trained weights have) and that the
    weights equal a second, identically seeded weights=None build.

Heads (training only, never used at inference):
  * CosineClassifier  stage 1: s * cos(theta) over 130 train_base species, optional
                      ArcFace additive angular margin m.
  * ProtoTemperature  stage 2: learnable temperature for cosine prototype logits.
"""
import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

EMBED_DIM = 512
INIT_RECORD = {"arch": "resnet18", "weights": None, "init": "torchvision default (Kaiming normal for conv, "
               "BN weight 1 / bias 0, linear default)", "pretrained_weights_loaded": 0}


class Encoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return F.normalize(self.backbone(x), dim=1)  # (B, 512), unit length


@contextlib.contextmanager
def _no_weight_downloads():
    """Any attempt to fetch pretrained weights while building raises."""
    import torch.hub
    from torchvision.models import _api

    def refuse(*a, **k):
        raise RuntimeError("pretrained weight download attempted while building the from-scratch encoder")

    saved = (torch.hub.load_state_dict_from_url, _api.WeightsEnum.get_state_dict)
    torch.hub.load_state_dict_from_url = refuse
    _api.WeightsEnum.get_state_dict = refuse
    try:
        yield
    finally:
        torch.hub.load_state_dict_from_url, _api.WeightsEnum.get_state_dict = saved


def build_encoder():
    with _no_weight_downloads():
        backbone = torchvision.models.resnet18(weights=None)  # random init, nothing loaded
    backbone.fc = nn.Identity()  # 512-d global-average-pooled features
    return Encoder(backbone)


def bn_fingerprint(encoder):
    """True if every BatchNorm layer still has its freshly initialised statistics."""
    for m in encoder.modules():
        if isinstance(m, nn.BatchNorm2d):
            if not (torch.all(m.running_mean == 0) and torch.all(m.running_var == 1)
                    and int(m.num_batches_tracked) == 0):
                return False
    return True


def verify_from_scratch(encoder, seed):
    """Run right after build_encoder() under torch.manual_seed(seed). Returns a log record."""
    if not bn_fingerprint(encoder):
        raise RuntimeError("encoder BatchNorm statistics are not fresh: weights were loaded")
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    twin = build_encoder()
    torch.random.set_rng_state(state)
    same = all(torch.equal(a, b) for a, b in zip(encoder.state_dict().values(), twin.state_dict().values()))
    if not same:
        raise RuntimeError("encoder differs from a seeded weights=None build")
    n_params = sum(p.numel() for p in encoder.parameters())
    return {**INIT_RECORD, "bn_stats_fresh": True, "matches_seeded_weights_none_build": True,
            "encoder_params": n_params}


class CosineClassifier(nn.Module):
    """logits = s * cos(theta_j); with margin m > 0 the true class uses cos(theta_y + m) (ArcFace)."""

    def __init__(self, n_classes, dim=EMBED_DIM, scale=16.0, margin=0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.normal_(self.weight, std=0.01)
        self.scale, self.margin = scale, margin

    def forward(self, emb, labels=None):
        # FP32 even under CUDA autocast (which would run F.linear in FP16): in FP16, 1 - 1e-7 rounds
        # to 1.0, so the clamp no longer keeps acos away from +-1 and ArcFace gets NaN gradients.
        with torch.autocast(device_type=emb.device.type, enabled=False):
            cos = F.linear(emb.float(), F.normalize(self.weight.float(), dim=1)).clamp(-1 + 1e-7, 1 - 1e-7)
            if self.margin > 0 and labels is not None:
                theta = torch.acos(cos)
                target = torch.cos(theta + self.margin)
                # keep the target logit monotonic when theta + m passes pi
                target = torch.where(theta + self.margin < math.pi, target, cos - self.margin * math.sin(self.margin))
                onehot = F.one_hot(labels, cos.shape[1]).bool()
                cos = torch.where(onehot, target, cos)
            return self.scale * cos


class ProtoTemperature(nn.Module):
    """Learnable temperature t (logits = t * cosine), stored as log t to stay positive."""

    def __init__(self, init=10.0):
        super().__init__()
        self.log_t = nn.Parameter(torch.tensor(math.log(init)))

    def forward(self):
        return self.log_t.exp()


def prototypes(support_emb, support_lbl, n_way):
    """Mean of the normalised support embeddings per class, re-normalised. support_lbl in 0..n_way-1."""
    protos = torch.stack([support_emb[support_lbl == c].mean(0) for c in range(n_way)])
    return F.normalize(protos, dim=1)


def proto_logits(query_emb, protos, temperature=1.0):
    return temperature * query_emb @ protos.t()  # cosine similarity (both unit length)
