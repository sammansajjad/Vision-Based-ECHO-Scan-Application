
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from cv_pipeline.camus_dataset import CAMUSDataset
from cv_pipeline.augmentation import (
    AugmentationConfig,
    augment_image_and_mask,
)

# Load one original CAMUS training sample without augmentation.
dataset = CAMUSDataset(
    split="train",
    view="4CH",
    phases=("ED", "ES"),
    target_size=(256, 256),
    augment=False,
)

sample = dataset[0]

image = sample["image"]
mask = sample["mask"]

# Apply the existing augmentation configuration.
rng = np.random.default_rng(42)
config = AugmentationConfig()

aug_image, aug_mask, params = augment_image_and_mask(
    image, mask, rng, config
)

# Report transformation details.
print("Patient:", sample["patient_id"])
print("Phase:", sample["phase"])
print("Original image shape:", image.shape)
print("Original LV pixels:", int(mask.sum()))
print("Augmented LV pixels:", int(aug_mask.sum()))
print(
    "Foreground retention:",
    round(int(aug_mask.sum()) / max(int(mask.sum()), 1), 4),
)
print("Augmentation parameters:", params)

# Visualize original and augmented image-mask pairs.
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[0, 0].set_title("Original image")

axes[0, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
axes[0, 1].set_title("Original LV mask")

axes[0, 2].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[0, 2].imshow(
    np.ma.masked_where(mask == 0, mask),
    cmap="spring",
    alpha=0.65,
)
axes[0, 2].set_title("Original overlay")

axes[1, 0].imshow(aug_image, cmap="gray", vmin=0, vmax=1)
axes[1, 0].set_title("Augmented image")

axes[1, 1].imshow(aug_mask, cmap="gray", vmin=0, vmax=1)
axes[1, 1].set_title("Augmented LV mask")

axes[1, 2].imshow(aug_image, cmap="gray", vmin=0, vmax=1)
axes[1, 2].imshow(
    np.ma.masked_where(aug_mask == 0, aug_mask),
    cmap="spring",
    alpha=0.65,
)
axes[1, 2].set_title("Augmented overlay")

for ax in axes.flat:
    ax.axis("off")

fig.suptitle(
    f"{sample['patient_id']} | 4CH | {sample['phase']} "
    "| Augmentation Inspection"
)

fig.tight_layout()

output_dir = "outputs/evaluations/augmentation_inspection"
from pathlib import Path

output_path = Path(output_dir)
output_path.mkdir(parents=True, exist_ok=True)

figure_path = output_path / "augmentation_sample.png"
fig.savefig(figure_path, dpi=150, bbox_inches="tight")
plt.close(fig)

print("Visualization saved to:", figure_path)


