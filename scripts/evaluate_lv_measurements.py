
"""Compare LV measurements from U-Net predictions and CAMUS ground truth."""

import csv
from pathlib import Path

import numpy as np
import torch

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.camus_dataset import CAMUSDataset
from cv_pipeline.mask_utils import to_binary_lv_mask
from cv_pipeline.measurements import measure_lv_cavity
from cv_pipeline.model_input import GeometryTransform, restore_mask_to_original
from cv_pipeline.models.unet import UNet


CHECKPOINT_PATH = Path(
    "outputs/checkpoints/"
    "unet_4ch_best_full_validation_exp013_scaleoff_seed123.pth"
)

OUTPUT_DIR = Path("outputs/evaluations/exp014_lv_measurements")
OUTPUT_CSV = OUTPUT_DIR / "validation_measurements.csv"

THRESHOLD = 0.50
DEVICE = torch.device("cpu")


def dice_score(ground_truth, prediction):
    """Calculate Dice for two non-empty binary masks."""
    gt = ground_truth.astype(bool)
    pred = prediction.astype(bool)

    denominator = gt.sum() + pred.sum()
    if denominator == 0:
        return 1.0

    return float(2 * (gt & pred).sum() / denominator)


def iou_score(ground_truth, prediction):
    """Calculate IoU for two binary masks."""
    gt = ground_truth.astype(bool)
    pred = prediction.astype(bool)

    union = np.logical_or(gt, pred).sum()
    if union == 0:
        return 1.0

    return float(np.logical_and(gt, pred).sum() / union)


def measurement_values(measurements):
    """Convert measurement dataclass into a CSV-friendly dictionary."""
    return {
        "area_mm2": measurements.area_mm2,
        "perimeter_mm": measurements.perimeter_mm,
        "equivalent_diameter_mm": measurements.equivalent_diameter_mm,
        "centroid_x_mm": measurements.centroid_x_mm,
        "centroid_y_mm": measurements.centroid_y_mm,
        "bounding_box_width_mm": measurements.bounding_box_width_mm,
        "bounding_box_height_mm": measurements.bounding_box_height_mm,
        "pixel_count": measurements.pixel_count,
    }


def main():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model = UNet(in_channels=1, out_channels=1).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    dataset = CAMUSDataset(
        split="validation",
        view="4CH",
        phases=("ED", "ES"),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for index in range(len(dataset)):
        sample = dataset[index]

        image_tensor = (
            torch.from_numpy(sample["image"])
            .unsqueeze(0)
            .unsqueeze(0)
            .to(DEVICE)
        )

        with torch.no_grad():
            logits = model(image_tensor)
            probabilities = torch.sigmoid(logits)
            prediction_256 = (
                probabilities.squeeze().cpu().numpy() >= THRESHOLD
            ).astype(np.uint8)

        geometry = GeometryTransform(**sample["geometry"])

        prediction_original = restore_mask_to_original(
            prediction_256,
            geometry,
        )

        image_input, original_labels, original_spacing = load_camus_frame(
            sample["patient_id"],
            view=sample["view"],
            phase=sample["phase"],
        )

        ground_truth_original = to_binary_lv_mask(original_labels)

        if prediction_original.shape != ground_truth_original.shape:
            raise ValueError(
                f"Original mask shape mismatch for "
                f"{sample['patient_id']} {sample['phase']}: "
                f"{prediction_original.shape} vs "
                f"{ground_truth_original.shape}"
            )

        if not np.allclose(sample["pixel_spacing"], original_spacing):
            raise ValueError(
                f"Pixel spacing mismatch for "
                f"{sample['patient_id']} {sample['phase']}"
            )

        gt_measurements = measure_lv_cavity(
            ground_truth_original,
            original_spacing,
        )

        pred_measurements = measure_lv_cavity(
            prediction_original,
            original_spacing,
        )

        gt_values = measurement_values(gt_measurements)
        pred_values = measurement_values(pred_measurements)

        row = {
            "patient_id": sample["patient_id"],
            "phase": sample["phase"],
            "view": sample["view"],
            "dice": dice_score(
                ground_truth_original,
                prediction_original,
            ),
            "iou": iou_score(
                ground_truth_original,
                prediction_original,
            ),
        }

        for key, gt_value in gt_values.items():
            pred_value = pred_values[key]

            row[f"gt_{key}"] = gt_value
            row[f"pred_{key}"] = pred_value

            difference = abs(pred_value - gt_value)
            row[f"abs_error_{key}"] = difference

            if key != "pixel_count" and gt_value != 0:
                row[f"relative_error_pct_{key}"] = (
                    difference / abs(gt_value)
                ) * 100.0

        rows.append(row)

        if (index + 1) % 10 == 0 or index == len(dataset) - 1:
            print(f"Evaluated {index + 1}/{len(dataset)} frames")

    if not rows:
        raise RuntimeError("No validation frames were evaluated")

    fieldnames = list(rows[0].keys())

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nExperiment: EXP-014 LV Measurement Comparison")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Postprocessing: None")
    print(f"Validation frames: {len(rows)}")
    print(f"Output CSV: {OUTPUT_CSV}")

    print("\nSegmentation overlap:")
    print(f"Mean Dice: {np.mean([r['dice'] for r in rows]):.4f}")
    print(f"Mean IoU:  {np.mean([r['iou'] for r in rows]):.4f}")

    measurement_keys = [
        "area_mm2",
        "perimeter_mm",
        "equivalent_diameter_mm",
        "bounding_box_width_mm",
        "bounding_box_height_mm",
    ]

    print("\nMeasurement comparison (absolute error):")

    for key in measurement_keys:
        errors = np.array([
            row[f"abs_error_{key}"] for row in rows
        ])

        print(
            f"{key}: "
            f"MAE={errors.mean():.4f}, "
            f"Median={np.median(errors):.4f}"
        )

    print("\nPhase-wise area error:")

    for phase in ("ED", "ES"):
        errors = [
            row["abs_error_area_mm2"]
            for row in rows
            if row["phase"] == phase
        ]

        if errors:
            print(
                f"{phase}: "
                f"MAE={np.mean(errors):.4f} mm², "
                f"Median={np.median(errors):.4f} mm²"
            )


if __name__ == "__main__":
    main()
