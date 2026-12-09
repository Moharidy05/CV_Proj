#badr
from pathlib import Path
from src.part_b_segmentation.inference import (
    load_segmentation_model,
    segment_image
)

# 1. Image to test
image_path = Path(
    r"C:\Users\Badr\PycharmProjects\CV Project\CVDatasetFall26\Cats\images\Birman\Birman_132.jpg"
)

# 2. Load segmentation model
model, device = load_segmentation_model()

print("Model loaded successfully!")
print("Device:", device)

# 3. Run segmentation
pred_mask, foreground, colored_mask = segment_image(
    model,
    image_path,
    device,
    parent_class="cat"
)

# 4. Save results
output_dir = Path("outputs/segmentation_test")
output_dir.mkdir(parents=True, exist_ok=True)

foreground.save(output_dir / "birman_segmented.png")
colored_mask.save(output_dir / "birman_mask.png")

print("Segmentation completed!")
print("Mask classes:", set(pred_mask.flatten().tolist()))
print("Results saved in:", output_dir)
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(foreground)
plt.title("Segmented Cat")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(colored_mask)
plt.title("Predicted Mask")
plt.axis("off")

plt.show()