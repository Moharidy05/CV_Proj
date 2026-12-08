import torch


class SegmentationMetrics:
    def __init__(self, num_classes=4, class_names=None):
        self.num_classes = num_classes
        self.class_names = class_names or ["background", "bird", "cat", "dog"]
        self.reset()

    def reset(self):
        self.conf_matrix = torch.zeros((self.num_classes, self.num_classes), dtype=torch.int64)

    @torch.no_grad()
    def update(self, logits, targets):
        preds = torch.argmax(logits, dim=1).view(-1).cpu()
        targets = targets.view(-1).cpu().to(torch.int64)

        valid = (targets >= 0) & (targets < self.num_classes)
        indices = self.num_classes * targets[valid] + preds[valid]
        hist = torch.bincount(indices, minlength=self.num_classes ** 2)
        self.conf_matrix += hist.reshape(self.num_classes, self.num_classes)

    def compute(self):
        cm = self.conf_matrix.float()
        tp = torch.diag(cm)
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp

        pixel_acc = tp.sum() / (cm.sum() + 1e-8)
        iou_per_class = tp / (tp + fp + fn + 1e-8)
        dice_per_class = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)

        results = {
            "pixel_acc": pixel_acc.item(),
            "miou": iou_per_class.mean().item(),
            "mdice": dice_per_class.mean().item(),
            "per_class_iou": {
                self.class_names[i]: iou_per_class[i].item()
                for i in range(self.num_classes)
            },
            "per_class_dice": {
                self.class_names[i]: dice_per_class[i].item()
                for i in range(self.num_classes)
            },
        }
        return results