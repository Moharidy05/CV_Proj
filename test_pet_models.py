
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from src.data.datasets import FineGrainedDataset


# 1. Project paths
project_root = Path(__file__).resolve().parent

val_csv = project_root / "splits" / "part_e_pet_recognition_val.csv"
output_dir = project_root / "outputs" / "part_e"

raw_path = output_dir / "dog_cat_raw_best.pth"
seg_path = output_dir / "dog_cat_segmented_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# 2. Load checkpoints
raw_checkpoint = torch.load(
    raw_path, map_location=device, weights_only=False
)

seg_checkpoint = torch.load(
    seg_path, map_location=device, weights_only=False
)

class_to_idx = raw_checkpoint["class_to_idx"]
idx_to_class = {v: k for k, v in class_to_idx.items()}

num_classes = len(class_to_idx)


# 3. Build ResNet18
def load_model(checkpoint):
    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model


raw_model = load_model(raw_checkpoint)
seg_model = load_model(seg_checkpoint)

print("Both models loaded successfully!")


# 4. Load the same validation sample in both modes
raw_dataset = FineGrainedDataset(
    val_csv,
    mode="raw",
    train=False,
    class_to_idx=class_to_idx
)

seg_dataset = FineGrainedDataset(
    val_csv,
    mode="segmented",
    train=False,
    class_to_idx=class_to_idx
)


# 5. Test one image
raw_image, actual_label = raw_dataset[0]
seg_image, _ = seg_dataset[0]

raw_image = raw_image.unsqueeze(0).to(device)
seg_image = seg_image.unsqueeze(0).to(device)

with torch.no_grad():
    raw_output = raw_model(raw_image)
    seg_output = seg_model(seg_image)

    raw_prediction = raw_output.argmax(dim=1).item()
    seg_prediction = seg_output.argmax(dim=1).item()


# 6. Display predictions
print("\n========== TEST RESULTS ==========")

print("Actual Breed:", idx_to_class[actual_label])

print("Raw Model Prediction:",
      idx_to_class[raw_prediction])

print("Segmented Model Prediction:",
      idx_to_class[seg_prediction])

print("==================================")
