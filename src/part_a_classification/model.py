import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


def build_parent_classifier(num_classes=3, pretrained=True):
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
