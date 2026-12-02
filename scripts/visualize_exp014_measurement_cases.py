
"""Visualize the five largest LV area-error cases from EXP-014."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.camus_dataset import CAMUSDataset
from cv_pipeline.mask_utils import to_binary_lv_mask
from cv_pipeline.measurements import measure_lv_cavity
from cv_pipeline.model_input import (
    GeometryTransform,
    restore_mask_to_original,
)
from cv_pipeline.models.unet import UNet


CHECKPOINT_PATH = Path(
    "outputs/checkpoints/"
    "unet_4ch_best_full_validation_exp013_scaleoff_seed123.pth"
)

OUTPUT_DIR = Path("outputs/evaluations/exp014_measurement_cases")

THRESHOLD = 0.50
DEVICE = torch.device("cpu")

TARGET_CASES = {
    ("patient0291", "ES"),
    ("patient0314", "ES"),
    ("patient0291", "ED"),
    ("patient0284", "ES"),
    ("patient0328", "ED"),
}


def dice_score(gt, pred):
    gt = gt.astype(bool)
    pred = pred.astype(bool)

    denominator = gt.sum() + pred.sum()
    if denominator == 0:
        return 1.0

    return float(2 * (gt & pred).sum() / denominator)


def iou_score(gt, pred):
    gt = gt.astype(bool)
    pred = pred.astype(bool)

    union = np.logical_or(gt, pred).sum()
    if union == 0:
        return 1.0

    return float(np.logical_and(gt, pred).sum() / union)


def create_visualization(
    patient_id,
    phase,
    image,
    gt,
    pred,
    spacing,
):
    gt_measurements = measure_lv_cavity(gt, spacing)
    pred_measurements = measure_lv_cavity(pred, spacing)

    dice = dice_score(gt, pred)
    iou = iou_score(gt, pred)

    gt_area = gt_measurements.area_mm2
    pred_area = pred_measurements.area_mm2
    signed_error = pred_area - gt_area
    absolute_error = abs(signed_error)

    # 0 = background, 1 = TP, 2 = FP, 3 = FN
    error_map = np.zeros(gt.shape, dtype=np.uint8)
    error_map[(gt == 1) & (pred == 1)] = 1
    error_map[(gt == 0) & (pred == 1)] = 2
    error_map[(gt == 1) & (pred == 0)] = 3

    tp = int(np.logical_and(gt == 1, pred == 1).sum())
    fp = int(np.logical_and(gt == 0, pred == 1).sum())
    fn = int(np.logical_and(gt == 1, pred == 0).sum())

    centroid_distance = np.sqrt(
        (
            gt_measurements.centroid_x_mm
            - pred_measurements.centroid_x_mm
        ) ** 2
        + (
            gt_measurements.centroid_y_mm
            - pred_measurements.centroid_y_mm
        ) ** 2
    )

    vmin, vmax = np.percentile(image, [1, 99])

    fig, axes = plt.subplots(1, 5, figsize=(25, 6))

    # 1. Original image
    axes[0].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title("Original ECHO image")

    # 2. Ground-truth overlay
    axes[1].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].imshow(
        np.ma.masked_where(gt == 0, gt),
        cmap=ListedColormap(["lime"]),
        alpha=0.55,
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("Ground-truth LV")

    # 3. Prediction overlay
    axes[2].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
    axes[2].imshow(
        np.ma.masked_where(pred == 0, pred),
        cmap=ListedColormap(["red"]),
        alpha=0.55,
        vmin=0,
        vmax=1,
    )
    axes[2].set_title("Predicted LV")

    # 4. Boundary comparison
    axes[3].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)

    if gt.any():
        axes[3].contour(
            gt.astype(float),
            levels=[0.5],
            colors="lime",
            linewidths=1.5,
        )

    if pred.any():
        axes[3].contour(
            pred.astype(float),
            levels=[0.5],
            colors="red",
            linewidths=1.5,
        )

    axes[3].set_title("Boundary comparison")
    axes[3].legend(
        handles=[
            Patch(color="lime", label="Ground truth"),
            Patch(color="red", label="Prediction"),
        ],
        loc="lower right",
        fontsize=8,
    )

    # 5. TP / FP / FN error map
    axes[4].imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
    axes[4].imshow(
        np.ma.masked_where(error_map == 0, error_map),
        cmap=ListedColormap(["lime", "red", "deepskyblue"]),
        vmin=1,
        vmax=3,
        alpha=0.75,
    )

    axes[4].set_title("Segmentation error map")
    axes[4].legend(
        handles=[
            Patch(color="lime", label="TP"),
            Patch(color="red", label="FP"),
            Patch(color="deepskyblue", label="FN"),
        ],
        loc="lower right",
        fontsize=8,
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{patient_id} | 4CH | {phase}\n"
        f"Dice={dice:.4f} | IoU={iou:.4f} | "
        f"GT area={gt_area:.1f} mm² | "
        f"Pred area={pred_area:.1f} mm² | "
        f"Signed error={signed_error:+.1f} mm²",
        fontsize=13,
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{patient_id}_4CH_{phase}.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\n{patient_id} | {phase}")
    print(f"  Dice: {dice:.4f}")
    print(f"  IoU: {iou:.4f}")
    print(f"  GT area: {gt_area:.2f} mm²")
    print(f"  Predicted area: {pred_area:.2f} mm²")
    print(f"  Signed area error: {signed_error:+.2f} mm²")
    print(f"  Absolute area error: {absolute_error:.2f} mm²")
    print(f"  Centroid displacement: {centroid_distance:.2f} mm")
    print(f"  TP: {tp} | FP: {fp} | FN: {fn}")
    print(f"  Saved: {output_path}")


def main():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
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

    completed = set()

    for index in range(len(dataset)):
        sample = dataset[index]
        case = (sample["patient_id"], sample["phase"])

        if case not in TARGET_CASES:
            continue

        image_tensor = (
            torch.from_numpy(sample["image"])
            .unsqueeze(0)
            .unsqueeze(0)
            .to(DEVICE)
        )

        with torch.no_grad():
            logits = model(image_tensor)
            probabilities_256 = (
                torch.sigmoid(logits).squeeze().cpu().numpy()
            )

        # Apply the EXP-014 threshold without postprocessing.
        prediction_256 = (
            probabilities_256 >= THRESHOLD
        ).astype(np.uint8)

        geometry = GeometryTransform(**sample["geometry"])

        # Restore the binary prediction to original image dimensions.
        prediction_original = restore_mask_to_original(
            prediction_256,
            geometry,
        )

        image_input, original_labels, original_spacing = load_camus_frame(
            sample["patient_id"],
            view=sample["view"],
            phase=sample["phase"],
        )

        original_image = np.asarray(image_input.image)
        gt_original = to_binary_lv_mask(original_labels)

        if prediction_original.shape != gt_original.shape:
            raise ValueError(f"Mask shape mismatch for {case}")

        if original_image.shape != gt_original.shape:
            raise ValueError(f"Image/mask shape mismatch for {case}")

        if not np.allclose(sample["pixel_spacing"], original_spacing):
            raise ValueError(f"Pixel spacing mismatch for {case}")

        create_visualization(
            patient_id=sample["patient_id"],
            phase=sample["phase"],
            image=original_image,
            gt=gt_original,
            pred=prediction_original,
            spacing=original_spacing,
        )

        completed.add(case)

    missing = TARGET_CASES - completed

    if missing:
        raise RuntimeError(
            f"Cases not found in validation dataset: {missing}"
        )

    print("\nEXP-014 visualization completed.")
    print(f"Cases generated: {len(completed)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
