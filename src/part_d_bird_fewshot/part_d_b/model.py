# author: ahmed | stage: part_d_b | model: resnet18_arcface_proto
"""part d-b segmented bird few-shot embedding model (ahmed)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as f
from torchvision import models


def build_backbone(arch="resnet18", pretrained=True):
    arch = arch.lower()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
    elif arch == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        net = models.resnet34(weights=weights)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        net = models.resnet50(weights=weights)
    else:
        raise ValueError(f"unsupported backbone: {arch}")

    in_features = net.fc.in_features
    net.fc = nn.Identity()
    return net, in_features


class bird_embedding_net(nn.Module):
    def __init__(self, arch="resnet18", embed_dim=512, pretrained=True, dropout=0.2):
        super().__init__()
        self.arch = arch
        self.embed_dim = embed_dim
        self.backbone, in_features = build_backbone(arch=arch, pretrained=pretrained)
        # bnneck keeps embedding norms balanced across species before l2 normalization
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )

    def forward(self, x):
        feats = self.backbone(x)
        emb = self.head(feats)
        return f.normalize(emb, p=2, dim=1)


class arcface_head(nn.Module):
    def __init__(self, num_classes, embed_dim=512, scale=24.0, margin=0.25):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def forward(self, emb, labels=None):
        # run in fp32 so acos clamping never overflows under amp fp16
        with torch.amp.autocast(device_type=emb.device.type, enabled=False):
            w = f.normalize(self.weight.float(), p=2, dim=1)
            cos = f.linear(emb.float(), w).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            if self.margin > 0.0 and labels is not None:
                theta = torch.acos(cos)
                target = torch.cos(theta + self.margin)
                monotonic = cos - self.margin * math.sin(self.margin)
                target = torch.where(theta + self.margin < math.pi, target, monotonic)
                one_hot = f.one_hot(labels.long(), num_classes=cos.shape[1]).bool()
                cos = torch.where(one_hot, target, cos)
            return self.scale * cos


class proto_scale(nn.Module):
    def __init__(self, init_scale=12.0):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))

    def forward(self):
        return self.log_scale.exp()


def compute_prototypes(support_emb, support_labels, n_way):
    protos = torch.stack([support_emb[support_labels == c].mean(dim=0) for c in range(n_way)])
    return f.normalize(protos, p=2, dim=1)


def prototype_logits(query_emb, prototypes, scale=1.0):
    return scale * (query_emb @ prototypes.t())
