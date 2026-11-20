
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from cv_pipeline.augmentation import (
    AugmentationConfig,
    augment_image_and_mask,
)
from cv_pipeline.camus_dataset import CAMUSDataset


SEED = 42

TARGETS = {
    ("patient0015", "ED"),
    ("patient0096", "ES"),
    ("patient0409", "ES"),
    ("patient0159", "ES"),
    ("patient0229", "ES"),
    ("patient0182", "ES"),
}
OUTPUT_DIR = Path(
    "outputs/evaluations/augmentation_preservation/extreme_cases"
)


def save_case(sample, augmented_image, augmented_mask, params):
    patient_id = sample["patient_id"]
    phase = sample["phase"]

    original_image = sample["image"]
    original_mask = sample["mask"]

    original_pixels = int(np.count_nonzero(original_mask))
    augmented_pixels = int(np.count_nonzero(augmented_mask))
    retention = augmented_pixels / original_pixels

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    panels = [
        (axes[0, 0], original_image, "Original image", None),
        (axes[0, 1], original_mask, "Original LV mask", "gray"),
        (axes[0, 2], original_image, "Original overlay", None),
        (axes[1, 0], augmented_image, "Augmented image", None),
        (axes[1, 1], augmented_mask, "Augmented LV mask", "gray"),
        (axes[1, 2], augmented_image, "Augmented overlay", None),
    ]

    for axis, image, title, cmap in panels:
        axis.imshow(image, cmap=cmap or "gray")
        axis.set_title(title)
        axis.axis("off")

    axes[0, 2].contour(
        original_mask,
        levels=[0.5],
        colors=["lime"],
        linewidths=1,
    )

    axes[1, 2].contour(
        augmented_mask,
        levels=[0.5],
        colors=["lime"],
        linewidths=1,
    )

    fig.suptitle(
        f"{patient_id} {phase} | "
        f"Retention: {retention:.4f} | "
        f"Angle: {params['angle_deg']:.2f}° | "
        f"Scale: {params['scale']:.4f}",
        fontsize=13,
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{patient_id}_{phase}.png"

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n{patient_id} {phase}")
    print(f"Original LV pixels: {original_pixels}")
    print(f"Augmented LV pixels: {augmented_pixels}")
    print(f"Foreground retention: {retention:.4f}")
    print(f"Parameters: {params}")
    print(f"Saved: {output_path}")


def main():
    dataset = CAMUSDataset(
        split="train",
        view="4CH",
        phases=("ED", "ES"),
        target_size=(256, 256),
        augment=False,
    )

    rng = np.random.default_rng(SEED)
    config = AugmentationConfig()

    found = set()

    print(f"Replaying audit sequence with seed {SEED}")

    for index in range(len(dataset)):
        sample = dataset[index]

        augmented_image, augmented_mask, params = (
            augment_image_and_mask(
                sample["image"],
                sample["mask"],
                rng,
                config,
            )
        )

        key = (sample["patient_id"], sample["phase"])

        if key in TARGETS:
            save_case(
                sample,
                augmented_image,
                augmented_mask,
                params,
            )
            found.add(key)

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(dataset)} frames")

    missing = TARGETS - found

    if missing:
        print("\nWARNING: These requested cases were not found:")
        for patient_id, phase in sorted(missing):
            print(patient_id, phase)
    else:
        print("\nAll four requested cases were visualized.")


if __name__ == "__main__":
    main()
