from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.mask_utils import to_binary_lv_mask
from cv_pipeline.model_input import transform_image, restore_mask_to_original
from cv_pipeline.models.unet import UNet

from inspect_exp015_ef_geometry import compute_diameters_with_geometry


PATIENT = "patient0001"
REFERENCE_EF = 54.0
THRESHOLD = 0.50

CHECKPOINTS = {
    "2CH": Path("outputs/checkpoints/unet_2ch_best_full_validation_exp017_2ch_baseline_s42.pth"),
    "4CH": Path("outputs/checkpoints/unet_4ch_best_full_validation_exp013_scaleoff_seed123.pth"),
}

OUTPUT_DIR = Path("outputs/evaluations/exp018_single_patient_ef")


def load_model(view):
    model = UNet()
    checkpoint = torch.load(
        CHECKPOINTS[view],
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def predict_mask(image, model):
    transformed, geometry = transform_image(image)
    normalized = transformed.astype(np.float32) / 255.0

    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probability = torch.sigmoid(logits)[0, 0].numpy()

    model_mask = (probability >= THRESHOLD).astype(np.uint8)
    return restore_mask_to_original(model_mask, geometry)


def get_four_masks(source):
    masks = {}

    for view in ("2CH", "4CH"):
        model, checkpoint = load_model(view)
        print(
            f"{view}: checkpoint epoch={checkpoint['epoch']}, "
            f"seed={checkpoint['seed']}"
        )

        for phase in ("ED", "ES"):
            image_input, labels, spacing = load_camus_frame(
                PATIENT, view, phase
            )

            image = np.asarray(image_input.image)
            gt_mask = to_binary_lv_mask(labels)

            predicted_mask = predict_mask(image, model)

            if predicted_mask.shape != gt_mask.shape:
                raise ValueError(
                    f"{view} {phase}: prediction/GT shape mismatch"
                )

            # Match the orientation and spacing convention audited in EXP-015.
            masks[(view, phase, "GT")] = (
                gt_mask.T, tuple(spacing[::-1])
            )
            masks[(view, phase, "Pred")] = (
                predicted_mask.T, tuple(spacing[::-1])
            )

    return masks


def calculate_volumes(masks, source):
    measurements = {}

    for view in ("2CH", "4CH"):
        for phase in ("ED", "ES"):
            mask, spacing = masks[(view, phase, source)]

            if not np.any(mask):
                raise ValueError(f"Empty mask: {view} {phase} {source}")

            geometry = compute_diameters_with_geometry(mask, spacing)
            measurements[(view, phase)] = geometry

    step_size = max(
        result["step_size_mm"]
        for result in measurements.values()
    )

    def volume_for_phase(phase):
        d2 = measurements[("2CH", phase)]["diameters_mm"].copy()
        d4 = measurements[("4CH", phase)]["diameters_mm"].copy()

        # Simpson biplane volume in mL.
        volume_mm3 = np.sum(d2 * d4) * step_size * np.pi / 4.0
        return round(float(volume_mm3 / 1000.0))

    edv = volume_for_phase("ED")
    esv = volume_for_phase("ES")

    if edv <= 0:
        raise ValueError(f"Invalid EDV: {edv}")

    ef = 100.0 * (edv - esv) / edv

    return {
        "EDV_mL": edv,
        "ESV_mL": esv,
        "EF_percent": round(ef),
        "common_step_mm": round(float(step_size), 5),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    masks = get_four_masks("unused") if False else None

    # Load masks once; both sources are evaluated with identical geometry.
    all_masks = {}
    models = {}

    for view in ("2CH", "4CH"):
        model, checkpoint = load_model(view)
        models[view] = model
        print(
            f"\nLoaded {view}: epoch={checkpoint['epoch']}, "
            f"seed={checkpoint['seed']}"
        )

        for phase in ("ED", "ES"):
            image_input, labels, spacing = load_camus_frame(
                PATIENT, view, phase
            )
            image = np.asarray(image_input.image)

            gt = to_binary_lv_mask(labels)
            pred = predict_mask(image, model)

            if not np.any(gt) or not np.any(pred):
                raise ValueError(f"Empty LV mask: {view} {phase}")

            if pred.shape != gt.shape:
                raise ValueError(f"Shape mismatch: {view} {phase}")

            oriented_spacing = tuple(spacing[::-1])
            all_masks[(view, phase, "GT")] = (gt.T, oriented_spacing)
            all_masks[(view, phase, "Pred")] = (pred.T, oriented_spacing)

            print(
                f"{view} {phase}: original shape={image.shape}, "
                f"spacing={spacing}, GT pixels={int(gt.sum())}, "
                f"Pred pixels={int(pred.sum())}"
            )

    rows = []

    for source in ("GT", "Pred"):
        result = calculate_volumes(all_masks, source)
        result["Mask_source"] = source
        result["CAMUS_reference_EF_percent"] = REFERENCE_EF
        result["EF_difference_percentage_points"] = round(
            result["EF_percent"] - REFERENCE_EF, 3
        )
        rows.append(result)

        print(f"\n{source} MASK RESULT")
        for key, value in result.items():
            print(f"  {key}: {value}")

    dataframe = pd.DataFrame(rows)
    output_csv = OUTPUT_DIR / f"{PATIENT}_ef_results.csv"
    dataframe.to_csv(output_csv, index=False)

    print(f"\nSaved: {output_csv}")
    print("\nEXP-018 single-patient calculation completed.")
    print("This is a preliminary engineering result, not clinical validation.")


if __name__ == "__main__":
    main()

