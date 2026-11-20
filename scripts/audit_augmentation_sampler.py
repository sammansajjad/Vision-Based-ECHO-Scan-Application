
"""Offline audit of the training augmentation proposal sampler.

Measures how the foreground-retention guard changes the proposed
transformation distribution. This script does not train a model or
modify the augmentation implementation.

Uses 1,000 independent proposals per official training frame.
Only the mask warp is needed to evaluate the acceptance rule.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from cv_pipeline.augmentation import AugmentationConfig
from cv_pipeline.camus_dataset import CAMUSDataset


SEED = 42
PROPOSALS_PER_FRAME = 1000

OUTPUT_DIR = Path("outputs/evaluations/augmentation_sampler_audit")

SCALE_BINS = np.linspace(0.9, 1.1, 21)
GROUP_COUNT = 4


def write_csv(path, records):
    if not records:
        raise ValueError(f"No records to write: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def quantile_groups(values, group_count=GROUP_COUNT):
    """Assign values to approximately equal-sized quantile groups."""
    edges = np.quantile(
        values,
        np.linspace(0.0, 1.0, group_count + 1),
    )
    return np.digitize(values, edges[1:-1], right=True)


def main():
    dataset = CAMUSDataset(
        split="train",
        view="4CH",
        phases=("ED", "ES"),
        target_size=(256, 256),
        augment=False,
    )

    config = AugmentationConfig()
    rng = np.random.default_rng(SEED)

    if len(dataset) == 0:
        raise RuntimeError("Training dataset is empty.")

    frame_data = []

    print(f"Training frames: {len(dataset)}")
    print(f"Proposals per frame: {PROPOSALS_PER_FRAME}")
    print(f"Total proposals: {len(dataset) * PROPOSALS_PER_FRAME}")
    print(f"Seed: {SEED}")
    print("Collecting frame metadata...")

    for index in range(len(dataset)):
        sample = dataset[index]
        mask = sample["mask"]

        original_pixels = int(mask.sum())

        if original_pixels == 0:
            raise ValueError(
                f"Empty LV mask: {sample['patient_id']} "
                f"{sample['phase']}"
            )

        ys, xs = np.nonzero(mask)

        frame_data.append({
            "patient_id": sample["patient_id"],
            "phase": sample["phase"],
            "mask": mask,
            "height": mask.shape[0],
            "width": mask.shape[1],
            "original_pixels": original_pixels,
            "centroid_x": float(xs.mean()),
            "centroid_y": float(ys.mean()),
        })

    areas = np.array(
        [frame["original_pixels"] for frame in frame_data],
        dtype=float,
    )
    centroid_x = np.array(
        [frame["centroid_x"] for frame in frame_data],
        dtype=float,
    )
    centroid_y = np.array(
        [frame["centroid_y"] for frame in frame_data],
        dtype=float,
    )

    area_groups = quantile_groups(areas)
    x_groups = quantile_groups(centroid_x)
    y_groups = quantile_groups(centroid_y)

    proposed_scales = []
    accepted_scales = []

    area_counts = [
        {"proposed": 0, "accepted": 0}
        for _ in range(GROUP_COUNT)
    ]

    position_counts = [
        [
            {"proposed": 0, "accepted": 0}
            for _ in range(GROUP_COUNT)
        ]
        for _ in range(GROUP_COUNT)
    ]

    frame_records = []

    total_accepted = 0
    total_proposed = 0

    print("Simulating proposals...")

    for frame_index, frame in enumerate(frame_data):
        mask = frame["mask"]
        height = frame["height"]
        width = frame["width"]
        original_pixels = frame["original_pixels"]

        centre = ((width - 1) / 2.0, (height - 1) / 2.0)
        minimum_foreground = (
            config.min_foreground_fraction * original_pixels
        )

        frame_proposed_scales = []
        frame_accepted_scales = []

        accepted_count = 0

        for _ in range(PROPOSALS_PER_FRAME):
            # Preserve the same random draw order as augmentation.py.
            angle = float(
                rng.uniform(
                    -config.max_rotation_deg,
                    config.max_rotation_deg,
                )
            )
            scale = float(rng.uniform(*config.scale_range))
            shift0 = float(
                rng.uniform(
                    -config.max_translation_axis0,
                    config.max_translation_axis0,
                )
            )
            shift1 = float(
                rng.uniform(
                    -config.max_translation_axis1,
                    config.max_translation_axis1,
                )
            )
            gain = float(rng.uniform(*config.gain_range))

            # Gain does not affect mask acceptance, but is sampled
            # to preserve the implementation's random draw sequence.
            _ = gain

            matrix = cv2.getRotationMatrix2D(
                centre,
                angle,
                scale,
            )
            matrix[0, 2] += shift1 * width
            matrix[1, 2] += shift0 * height

            transformed_mask = cv2.warpAffine(
                np.ascontiguousarray(mask),
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            transformed_pixels = int(transformed_mask.sum())

            accepted = transformed_pixels >= minimum_foreground

            proposed_scales.append(scale)
            frame_proposed_scales.append(scale)

            total_proposed += 1

            area_group = int(area_groups[frame_index])
            x_group = int(x_groups[frame_index])
            y_group = int(y_groups[frame_index])

            area_counts[area_group]["proposed"] += 1
            position_counts[y_group][x_group]["proposed"] += 1

            if accepted:
                accepted_count += 1
                accepted_scales.append(scale)
                frame_accepted_scales.append(scale)

                total_accepted += 1
                area_counts[area_group]["accepted"] += 1
                position_counts[y_group][x_group]["accepted"] += 1

        frame_records.append({
            "patient_id": frame["patient_id"],
            "phase": frame["phase"],
            "original_lv_pixels": original_pixels,
            "centroid_x": frame["centroid_x"],
            "centroid_y": frame["centroid_y"],
            "area_group": area_group + 1,
            "x_position_group": x_group + 1,
            "y_position_group": y_group + 1,
            "proposals": PROPOSALS_PER_FRAME,
            "accepted": accepted_count,
            "rejected": PROPOSALS_PER_FRAME - accepted_count,
            "acceptance_rate": (
                accepted_count / PROPOSALS_PER_FRAME
            ),
            "mean_proposed_scale": float(
                np.mean(frame_proposed_scales)
            ),
            "mean_accepted_scale": (
                float(np.mean(frame_accepted_scales))
                if frame_accepted_scales
                else float("nan")
            ),
        })

        if (frame_index + 1) % 100 == 0:
            print(
                f"Processed {frame_index + 1}/{len(frame_data)} frames"
            )

    proposed_scales = np.asarray(proposed_scales)
    accepted_scales = np.asarray(accepted_scales)

    overall_rate = total_accepted / total_proposed

    # Scale histogram: proposed and accepted counts in identical bins.
    proposed_hist, _ = np.histogram(
        proposed_scales,
        bins=SCALE_BINS,
    )
    accepted_hist, _ = np.histogram(
        accepted_scales,
        bins=SCALE_BINS,
    )

    scale_records = []

    for index in range(len(SCALE_BINS) - 1):
        scale_records.append({
            "scale_lower": SCALE_BINS[index],
            "scale_upper": SCALE_BINS[index + 1],
            "proposed_count": int(proposed_hist[index]),
            "accepted_count": int(accepted_hist[index]),
            "acceptance_rate": (
                accepted_hist[index] / proposed_hist[index]
                if proposed_hist[index] else float("nan")
            ),
        })

    area_records = []

    for group_index, counts in enumerate(area_counts):
        area_records.append({
            "area_group": group_index + 1,
            "frame_count": int(np.sum(area_groups == group_index)),
            "proposed": counts["proposed"],
            "accepted": counts["accepted"],
            "rejected": counts["proposed"] - counts["accepted"],
            "acceptance_rate": (
                counts["accepted"] / counts["proposed"]
                if counts["proposed"] else float("nan")
            ),
        })

    position_records = []

    for y_index in range(GROUP_COUNT):
        for x_index in range(GROUP_COUNT):
            counts = position_counts[y_index][x_index]

            position_records.append({
                "y_position_group": y_index + 1,
                "x_position_group": x_index + 1,
                "frame_count": int(np.sum(
                    (y_groups == y_index)
                    & (x_groups == x_index)
                )),
                "proposed": counts["proposed"],
                "accepted": counts["accepted"],
                "rejected": counts["proposed"] - counts["accepted"],
                "acceptance_rate": (
                    counts["accepted"] / counts["proposed"]
                    if counts["proposed"] else float("nan")
                ),
            })

    summary_records = [{
        "seed": SEED,
        "training_frames": len(frame_data),
        "proposals_per_frame": PROPOSALS_PER_FRAME,
        "total_proposals": total_proposed,
        "total_accepted": total_accepted,
        "total_rejected": total_proposed - total_accepted,
        "overall_acceptance_rate": overall_rate,
        "overall_rejection_rate": 1.0 - overall_rate,
        "proposed_scale_mean": float(np.mean(proposed_scales)),
        "accepted_scale_mean": float(np.mean(accepted_scales)),
        "proposed_scale_median": float(np.median(proposed_scales)),
        "accepted_scale_median": float(np.median(accepted_scales)),
        "proposed_scale_std": float(np.std(proposed_scales)),
        "accepted_scale_std": float(np.std(accepted_scales)),
        "accepted_scale_min": float(np.min(accepted_scales)),
        "accepted_scale_max": float(np.max(accepted_scales)),
    }]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_csv(OUTPUT_DIR / "sampler_summary.csv", summary_records)
    write_csv(OUTPUT_DIR / "scale_distribution.csv", scale_records)
    write_csv(OUTPUT_DIR / "acceptance_by_area.csv", area_records)
    write_csv(OUTPUT_DIR / "acceptance_by_position.csv", position_records)
    write_csv(OUTPUT_DIR / "frame_acceptance.csv", frame_records)

    print("\n=== AUGMENTATION SAMPLER AUDIT ===")
    print(f"Frames: {len(frame_data)}")
    print(f"Proposals: {total_proposed}")
    print(f"Accepted: {total_accepted}")
    print(f"Rejected: {total_proposed - total_accepted}")
    print(f"Acceptance rate: {overall_rate:.4%}")
    print(f"Rejection rate: {1.0 - overall_rate:.4%}")

    print("\nScale distribution:")
    print(f"Proposed mean: {np.mean(proposed_scales):.5f}")
    print(f"Accepted mean: {np.mean(accepted_scales):.5f}")
    print(f"Proposed median: {np.median(proposed_scales):.5f}")
    print(f"Accepted median: {np.median(accepted_scales):.5f}")

    print(f"\nCSV files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
