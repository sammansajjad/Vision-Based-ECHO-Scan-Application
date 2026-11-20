
"""Geometric preservation audit for CAMUS training-time augmentation.

This script does not train a model or modify augmentation settings.
It measures affine-transform consistency on the official training split.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from cv_pipeline.augmentation import (
    AugmentationConfig,
    augment_image_and_mask,
)
from cv_pipeline.camus_dataset import CAMUSDataset


SEED = 42
OUTPUT_DIR = Path(
    "outputs/evaluations/augmentation_preservation"
)
CSV_PATH = OUTPUT_DIR / "augmentation_geometry_audit.csv"


def build_affine_matrix(shape, params):
    """Reconstruct the affine matrix used by augmentation.py."""
    height, width = shape
    centre = ((width - 1) / 2.0, (height - 1) / 2.0)

    matrix = cv2.getRotationMatrix2D(
        centre,
        params["angle_deg"],
        params["scale"],
    )

    matrix[0, 2] += params["translate_axis1"] * width
    matrix[1, 2] += params["translate_axis0"] * height

    return matrix


def centroid(mask):
    """Return foreground centroid as (x, y), or None for an empty mask."""
    ys, xs = np.nonzero(mask)

    if len(xs) == 0:
        return None

    return np.array(
        [xs.mean(), ys.mean()],
        dtype=np.float64,
    )


def dice_iou(mask_a, mask_b):
    """Calculate binary Dice and IoU."""
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)

    intersection = int(np.logical_and(a, b).sum())
    total = int(a.sum() + b.sum())
    union = int(np.logical_or(a, b).sum())

    dice = (
        2.0 * intersection / total
        if total > 0
        else 1.0
    )

    iou = (
        intersection / union
        if union > 0
        else 1.0
    )

    return dice, iou


def boundary_points(mask):
    """Extract foreground boundary pixels."""
    binary = mask.astype(np.uint8)

    eroded = cv2.erode(
        binary,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )

    return np.logical_and(binary > 0, eroded == 0)


def symmetric_boundary_distances(mask_a, mask_b):
    """Return mean and 95th-percentile symmetric boundary distances."""
    boundary_a = boundary_points(mask_a)
    boundary_b = boundary_points(mask_b)

    if not boundary_a.any() or not boundary_b.any():
        return float("nan"), float("nan")

    distance_to_a = cv2.distanceTransform(
        (~boundary_a).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )

    distance_to_b = cv2.distanceTransform(
        (~boundary_b).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )

    distances_a_to_b = distance_to_b[boundary_a]
    distances_b_to_a = distance_to_a[boundary_b]

    distances = np.concatenate(
        [distances_a_to_b, distances_b_to_a]
    )

    return (
        float(distances.mean()),
        float(np.percentile(distances, 95)),
    )


def component_count(mask):
    """Count connected foreground components."""
    count, _ = cv2.connectedComponents(
        mask.astype(np.uint8),
        connectivity=8,
    )

    # Subtract the background component.
    return int(count - 1)


def audit_sample(original_mask, augmented_mask, params):
    """Calculate geometric consistency metrics for one sample."""
    original_pixels = int(np.count_nonzero(original_mask))
    augmented_pixels = int(np.count_nonzero(augmented_mask))

    retention = (
        augmented_pixels / original_pixels
        if original_pixels > 0
        else float("nan")
    )

    original_components = component_count(original_mask)
    augmented_components = component_count(augmented_mask)

    if not params["applied"]:
        return {
            "foreground_retention": retention,
            "centroid_error_px": 0.0,
            "roundtrip_dice": 1.0,
            "roundtrip_iou": 1.0,
            "boundary_mean_distance_px": 0.0,
            "boundary_p95_distance_px": 0.0,
            "original_components": original_components,
            "augmented_components": augmented_components,
            "component_count_changed": False,
        }

    matrix = build_affine_matrix(
        original_mask.shape,
        params,
    )

    inverse_matrix = cv2.invertAffineTransform(matrix)

    height, width = original_mask.shape

    recovered_mask = cv2.warpAffine(
        np.ascontiguousarray(augmented_mask),
        inverse_matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    recovered_mask = (recovered_mask > 0).astype(np.uint8)

    roundtrip_dice, roundtrip_iou = dice_iou(
        original_mask,
        recovered_mask,
    )

    original_centroid = centroid(original_mask)
    augmented_centroid = centroid(augmented_mask)

    if (
        original_centroid is not None
        and augmented_centroid is not None
    ):
        expected_centroid = (
            matrix[:, :2] @ original_centroid
            + matrix[:, 2]
        )

        centroid_error = float(
            np.linalg.norm(
                augmented_centroid - expected_centroid
            )
        )
    else:
        centroid_error = float("nan")

    boundary_mean, boundary_p95 = (
        symmetric_boundary_distances(
            original_mask,
            recovered_mask,
        )
    )

    return {
        "foreground_retention": retention,
        "centroid_error_px": centroid_error,
        "roundtrip_dice": roundtrip_dice,
        "roundtrip_iou": roundtrip_iou,
        "boundary_mean_distance_px": boundary_mean,
        "boundary_p95_distance_px": boundary_p95,
        "original_components": original_components,
        "augmented_components": augmented_components,
        "component_count_changed": (
            original_components != augmented_components
        ),
    }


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
    print("Running geometric preservation audit...")

    for index in range(len(dataset)):
        sample = dataset[index]

        original_image = sample["image"]
        original_mask = sample["mask"]

        _, augmented_mask, params = augment_image_and_mask(
            original_image,
            original_mask,
            rng,
            config,
        )

        metrics = audit_sample(
            original_mask,
            augmented_mask,
            params,
        )

        records.append({
            "patient_id": sample["patient_id"],
            "phase": sample["phase"],
            "applied": params["applied"],
            "attempts": params["attempts"],
            "angle_deg": params["angle_deg"],
            "scale": params["scale"],
            "translate_axis0": params["translate_axis0"],
            "translate_axis1": params["translate_axis1"],
            **metrics,
        })

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(dataset)} frames"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys(),
        )
        writer.writeheader()
        writer.writerows(records)

    applied_records = [
        record for record in records
        if record["applied"]
    ]

    print("\n=== GEOMETRIC PRESERVATION AUDIT ===")
    print(f"Total frames: {len(records)}")
    print(f"Applied: {len(applied_records)}")
    print(f"Not applied: {len(records) - len(applied_records)}")

    if applied_records:
        for field in (
            "centroid_error_px",
            "roundtrip_dice",
            "roundtrip_iou",
            "boundary_mean_distance_px",
            "boundary_p95_distance_px",
            "foreground_retention",
        ):
            values = np.array(
                [record[field] for record in applied_records],
                dtype=float,
            )

            values = values[np.isfinite(values)]

            print(
                f"{field}: "
                f"mean={values.mean():.6f}, "
                f"median={np.median(values):.6f}, "
                f"min={values.min():.6f}, "
                f"max={values.max():.6f}"
            )

        changed = sum(
            record["component_count_changed"]
            for record in applied_records
        )

        print(
            "Component count changed: "
            f"{changed}/{len(applied_records)}"
        )

    print(f"\nCSV saved: {CSV_PATH}")


if __name__ == "__main__":
    main()
