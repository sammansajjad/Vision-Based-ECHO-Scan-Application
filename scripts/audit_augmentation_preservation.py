
import csv
from pathlib import Path

import numpy as np

from cv_pipeline.augmentation import (
    AugmentationConfig,
    augment_image_and_mask,
)
from cv_pipeline.camus_dataset import CAMUSDataset


SEED = 42
OUTPUT_DIR = Path("outputs/evaluations/augmentation_preservation")
CSV_PATH = OUTPUT_DIR / "augmentation_audit.csv"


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
    records = []

    print(f"Training frames: {len(dataset)}")
    print(f"Audit seed: {SEED}")
    print("Running augmentation audit...")

    for index in range(len(dataset)):
        sample = dataset[index]

        original_image = sample["image"]
        original_mask = sample["mask"]

        augmented_image, augmented_mask, params = (
            augment_image_and_mask(
                original_image,
                original_mask,
                rng,
                config,
            )
        )

        original_pixels = int(np.count_nonzero(original_mask))
        augmented_pixels = int(np.count_nonzero(augmented_mask))

        retention = (
            augmented_pixels / original_pixels
            if original_pixels > 0
            else float("nan")
        )

        records.append({
            "patient_id": sample["patient_id"],
            "phase": sample["phase"],
            "applied": params["applied"],
            "attempts": params["attempts"],
            "original_lv_pixels": original_pixels,
            "augmented_lv_pixels": augmented_pixels,
            "foreground_retention": retention,
            "angle_deg": params["angle_deg"],
            "scale": params["scale"],
            "translate_axis0": params["translate_axis0"],
            "translate_axis1": params["translate_axis1"],
            "gain": params["gain"],
        })

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(dataset)} frames")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys(),
        )
        writer.writeheader()
        writer.writerows(records)

    applied = sum(record["applied"] for record in records)
    rejected = len(records) - applied
    attempts = [record["attempts"] for record in records]
    retention_values = np.array(
        [record["foreground_retention"] for record in records],
        dtype=float,
    )
    retention_values = retention_values[np.isfinite(retention_values)]

    print("\n=== AUGMENTATION PRESERVATION AUDIT ===")
    print(f"Total frames: {len(records)}")
    print(f"Applied: {applied}")
    print(f"Not applied: {rejected}")
    print(f"Mean attempts: {np.mean(attempts):.2f}")
    print(f"Maximum attempts: {max(attempts)}")

    if len(retention_values):
        print(f"Retention minimum: {np.min(retention_values):.4f}")
        print(f"Retention median: {np.median(retention_values):.4f}")
        print(f"Retention mean: {np.mean(retention_values):.4f}")
        print(f"Retention maximum: {np.max(retention_values):.4f}")

    print(f"\nCSV saved to: {CSV_PATH}")


if __name__ == "__main__":
    main()
