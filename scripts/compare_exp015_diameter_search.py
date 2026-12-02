"""Compare CAMUS diameter-search initialization strategies.

Diagnostic only. Preserves the original EXP-015 implementation.
Does not estimate EF or use model predictions.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.mask_utils import to_binary_lv_mask
from inspect_exp015_ef_geometry import (
    compute_diameters_with_geometry,
)


PATIENTS = [
    "patient0001",
    "patient0046",
    "patient0093",
    "patient0138",
    "patient0182",
    "patient0318",
    "patient0367",
    "patient0411",
    "patient0455",
    "patient0500",
]

PHASES = ("ED", "ES")

ORIGINAL_START_PX = 8.0
ALTERNATIVE_START_PX = 0.5
SEARCH_INCREMENT_PX = 0.5

OUTPUT_DIR = Path(
    "outputs/evaluations/exp015_diameter_search_comparison"
)


def search_to_edge(
    mask, point, normal, start_distance, require_inside=False
):
    """Search for background, optionally requiring an initial LV pixel."""

    distance = start_distance
    initial_position = point + distance * normal
    initial_y, initial_x = np.round(initial_position).astype(int)

    if not (
        0 <= initial_y < mask.shape[0]
        and 0 <= initial_x < mask.shape[1]
    ):
        return {
            "distance_px": np.nan,
            "status": "invalid_start_out_of_bounds",
            "initial_mask_value": None,
        }

    initial_value = int(mask[initial_y, initial_x])

    if initial_value == 0 and require_inside:
        return {
            "distance_px": np.nan,
            "status": "invalid_start_outside",
            "initial_mask_value": initial_value,
        }

    while True:
        position = point + distance * normal
        y, x = np.round(position).astype(int)

        if not (
            0 <= y < mask.shape[0]
            and 0 <= x < mask.shape[1]
        ):
            return {
                "distance_px": np.nan,
                "status": "out_of_bounds",
                "initial_mask_value": initial_value,
            }

        if mask[y, x] == 0:
            status = (
                "initial_background"
                if distance == start_distance and initial_value == 0
                else "valid_crossing"
            )
            return {
                "distance_px": float(distance),
                "status": status,
                "initial_mask_value": initial_value,
            }

        distance += SEARCH_INCREMENT_PX


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    for patient in PATIENTS:
        for phase in PHASES:
            _, labels, spacing = load_camus_frame(
                patient,
                "4CH",
                phase,
            )

            mask = to_binary_lv_mask(labels).T
            spacing = spacing[::-1]

            reference = compute_diameters_with_geometry(
                mask,
                spacing,
            )

            resized_mask = reference["resized_mask"]
            normal = (
                reference["edge_points_a"][0]
                - reference["sample_points"][0]
            )
            normal /= np.linalg.norm(normal)

            for index, point in enumerate(
                reference["sample_points"]
            ):
                original_a = search_to_edge(
                    resized_mask,
                    point,
                    normal,
                    ORIGINAL_START_PX,
                    require_inside=False,
                )

                original_b = search_to_edge(
                    resized_mask,
                    point,
                    -normal,
                    ORIGINAL_START_PX,
                    require_inside=False,
                )

                alternative_a = search_to_edge(
                    resized_mask,
                    point,
                    normal,
                    ALTERNATIVE_START_PX,
                    require_inside=True,
                )

                alternative_b = search_to_edge(
                    resized_mask,
                    point,
                    -normal,
                    ALTERNATIVE_START_PX,
                    require_inside=True,
                )

                # Preserve the original CAMUS return values, including
                # cases where its initial 8-pixel sample is already background.
                original_valid = (
                    np.isfinite(original_a["distance_px"])
                    and np.isfinite(original_b["distance_px"])
                )

                alternative_valid = (
                    alternative_a["status"] == "valid_crossing"
                    and alternative_b["status"] == "valid_crossing"
                )

                original_diameter = (
                    (
                        original_a["distance_px"]
                        + original_b["distance_px"]
                    )
                    * reference["isotropic_spacing_mm"]
                    if original_valid
                    else np.nan
                )

                alternative_diameter = (
                    (
                        alternative_a["distance_px"]
                        + alternative_b["distance_px"]
                    )
                    * reference["isotropic_spacing_mm"]
                    if alternative_valid
                    else np.nan
                )

                records.append({
                    "patient": patient,
                    "phase": phase,
                    "diameter_index": index + 1,
                    "original_side_a_px": original_a["distance_px"],
                    "original_side_b_px": original_b["distance_px"],
                    "original_side_a_status": original_a["status"],
                    "original_side_b_status": original_b["status"],
                    "original_diameter_mm": original_diameter,
                    "alternative_side_a_px": alternative_a["distance_px"],
                    "alternative_side_b_px": alternative_b["distance_px"],
                    "alternative_side_a_status": alternative_a["status"],
                    "alternative_side_b_status": alternative_b["status"],
                    "alternative_diameter_mm": alternative_diameter,
                    "diameter_difference_mm": (
                        alternative_diameter - original_diameter
                        if original_valid and alternative_valid
                        else np.nan
                    ),
                    "original_valid": original_valid,
                    "alternative_valid": alternative_valid,
                })

    df = pd.DataFrame(records)

    csv_path = OUTPUT_DIR / "diameter_search_comparison.csv"
    df.to_csv(csv_path, index=False)

    print("\nEXP-015B comparison completed.")
    print(f"Total diameter positions: {len(df)}")
    print(f"CSV saved: {csv_path}")

    for method in ("original", "alternative"):
        valid = df[f"{method}_valid"].sum()
        print(
            f"{method.capitalize()} valid diameters: "
            f"{valid}/{len(df)}"
        )

    print("\nAlternative search status counts:")

    for column in (
        "alternative_side_a_status",
        "alternative_side_b_status",
    ):
        print(f"\n{column}")
        print(df[column].value_counts().to_string())

    print("\nOriginal initialization-limited measurements:")
    print(
        df[
            (df["original_side_a_px"] == ORIGINAL_START_PX)
            | (df["original_side_b_px"] == ORIGINAL_START_PX)
        ][
            ["patient", "phase", "diameter_index"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()