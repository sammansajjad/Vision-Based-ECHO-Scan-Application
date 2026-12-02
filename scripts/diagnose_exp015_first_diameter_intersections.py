"""Diagnose boundary intersections for the first CAMUS LV diameter.

Diagnostic only. Preserves the original EXP-015 implementation.
Uses the same isotropically resized binary masks and first-diameter
geometry, then samples the complete line at sub-pixel intervals.

Does not estimate EF or use model predictions.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.mask_utils import to_binary_lv_mask
from inspect_exp015_ef_geometry import compute_diameters_with_geometry
from compare_exp015_diameter_search import (
    ORIGINAL_START_PX,
    search_to_edge,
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

SAMPLE_STEP_PX = 0.1
BOUNDARY_LEVEL = 0.5

OUTPUT_DIR = Path(
    "outputs/evaluations/exp015_first_diameter_intersections"
)


def bilinear_mask_value(mask, point):
    """Interpolate a mask value at floating-point (row, column)."""

    row, col = np.asarray(point, dtype=float)

    if (
        row < 0
        or col < 0
        or row >= mask.shape[0] - 1
        or col >= mask.shape[1] - 1
    ):
        return np.nan

    row0 = int(np.floor(row))
    col0 = int(np.floor(col))

    row_fraction = row - row0
    col_fraction = col - col0

    top_left = float(mask[row0, col0])
    top_right = float(mask[row0, col0 + 1])
    bottom_left = float(mask[row0 + 1, col0])
    bottom_right = float(mask[row0 + 1, col0 + 1])

    top = (
        top_left * (1.0 - col_fraction)
        + top_right * col_fraction
    )

    bottom = (
        bottom_left * (1.0 - col_fraction)
        + bottom_right * col_fraction
    )

    return (
        top * (1.0 - row_fraction)
        + bottom * row_fraction
    )


def interpolate_crossing(t0, value0, t1, value1):
    """Estimate where a sampled line crosses the 0.5 mask level."""

    difference = value1 - value0

    if difference == 0:
        return float((t0 + t1) / 2.0)

    fraction = (BOUNDARY_LEVEL - value0) / difference

    return float(t0 + fraction * (t1 - t0))


def find_inside_intervals(distances, values):
    """Find complete intervals where the interpolated mask is > 0.5."""

    inside = np.isfinite(values) & (values > BOUNDARY_LEVEL)

    intervals = []
    index = 0

    while index < len(inside):
        if not inside[index]:
            index += 1
            continue

        start = index

        while index + 1 < len(inside) and inside[index + 1]:
            index += 1

        end = index

        if start == 0 or end == len(inside) - 1:
            index += 1
            continue

        if not (
            np.isfinite(values[start - 1])
            and np.isfinite(values[end + 1])
        ):
            index += 1
            continue

        entry = interpolate_crossing(
            distances[start - 1],
            values[start - 1],
            distances[start],
            values[start],
        )

        exit = interpolate_crossing(
            distances[end],
            values[end],
            distances[end + 1],
            values[end + 1],
        )

        intervals.append({
            "entry_px": entry,
            "exit_px": exit,
            "width_px": float(exit - entry),
            "midpoint_px": float((entry + exit) / 2.0),
        })

        index += 1

    return intervals


def inspect_line(mask, point, normal):
    """Sample the full line through a point in both normal directions."""

    distances = np.arange(
        -2.0 * max(mask.shape),
        2.0 * max(mask.shape) + SAMPLE_STEP_PX,
        SAMPLE_STEP_PX,
    )

    values = np.asarray([
        bilinear_mask_value(
            mask,
            point + distance * normal,
        )
        for distance in distances
    ])

    intervals = find_inside_intervals(distances, values)

    center_value = bilinear_mask_value(mask, point)

    if intervals:
        nearest = min(
            intervals,
            key=lambda item: abs(item["midpoint_px"]),
        )
    else:
        nearest = None

    return {
        "center_interpolated_value": center_value,
        "inside_interval_count": len(intervals),
        "intervals": intervals,
        "nearest_interval": nearest,
    }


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
            point = reference["sample_points"][0]

            normal = (
                reference["edge_points_a"][0] - point
            )
            normal /= np.linalg.norm(normal)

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

            original_diameter_mm = (
                original_a["distance_px"]
                + original_b["distance_px"]
            ) * reference["isotropic_spacing_mm"]

            diagnostic = inspect_line(
                resized_mask,
                point,
                normal,
            )

            nearest = diagnostic["nearest_interval"]

            if nearest is None:
                entry_px = np.nan
                exit_px = np.nan
                width_px = np.nan
                interval_midpoint_px = np.nan
                width_mm = np.nan
            else:
                entry_px = nearest["entry_px"]
                exit_px = nearest["exit_px"]
                width_px = nearest["width_px"]
                interval_midpoint_px = nearest["midpoint_px"]
                width_mm = (
                    width_px * reference["isotropic_spacing_mm"]
                )

            records.append({
                "patient": patient,
                "phase": phase,
                "first_sample_row": float(point[0]),
                "first_sample_col": float(point[1]),
                "normal_row": float(normal[0]),
                "normal_col": float(normal[1]),
                "center_interpolated_value": (
                    diagnostic["center_interpolated_value"]
                ),
                "inside_interval_count": (
                    diagnostic["inside_interval_count"]
                ),
                "nearest_interval_entry_signed_px": entry_px,
                "nearest_interval_exit_signed_px": exit_px,
                "nearest_interval_midpoint_signed_px": (
                    interval_midpoint_px
                ),
                "boundary_to_boundary_width_px": width_px,
                "boundary_to_boundary_width_mm": width_mm,
                "original_side_a_px": original_a["distance_px"],
                "original_side_b_px": original_b["distance_px"],
                "original_side_a_status": original_a["status"],
                "original_side_b_status": original_b["status"],
                "original_first_diameter_mm": original_diameter_mm,
                "isotropic_spacing_mm": (
                    reference["isotropic_spacing_mm"]
                ),
            })

    df = pd.DataFrame(records)

    csv_path = OUTPUT_DIR / "first_diameter_intersections.csv"
    df.to_csv(csv_path, index=False)

    print("\nEXP-015 first-diameter intersection diagnostic completed.")
    print(f"Patient-phase cases: {len(df)}")
    print(f"CSV saved: {csv_path}")

    print("\nInside-interval counts:")
    print(df["inside_interval_count"].value_counts().sort_index())

    print("\nCase summary:")
    print(
        df[
            [
                "patient",
                "phase",
                "center_interpolated_value",
                "inside_interval_count",
                "boundary_to_boundary_width_mm",
                "original_first_diameter_mm",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
