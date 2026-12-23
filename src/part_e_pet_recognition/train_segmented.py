from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights

from src.data.datasets import FineGrainedDataset



project_root = Path(__file__).resolve().parents[2]

train_csv = project_root / "splits" / "part_e_pet_recognition_train.csv"
val_csv = project_root / "splits" / "part_e_pet_recognition_val.csv"

output_dir = project_root / "outputs" / "part_e"



batch_size = 16
epochs = 5
lr = 0.0001


def main():
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)



    print("Loading original images...")

    train_dataset = FineGrainedDataset(
        train_csv,
        mode="segmented",
        train=True
    )

    val_dataset = FineGrainedDataset(
        val_csv,
        mode="segmented",
        train=False,
        class_to_idx=train_dataset.class_to_idx
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    num_classes = len(train_dataset.class_to_idx)

    print("Number of classes:", num_classes)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))


    print("Loading pretrained ResNet18...")

    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    model = model.to(device)



    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )



    best_accuracy = 0.0

    for epoch in range(epochs):

        model.train()
        total_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)


        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                predictions = outputs.argmax(dim=1)

                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {average_loss:.4f} "
            f"Validation Accuracy: {accuracy:.2f}%"
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": train_dataset.class_to_idx,
                },
                output_dir / "dog_cat_segmented_best.pth"
            )

            print("Best model saved")

    print("\nTraining finished!")
    print("Best Validation Accuracy:", best_accuracy)


if __name__ == "__main__":
    main()
