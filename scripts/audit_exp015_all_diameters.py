from pathlib import Path

import numpy as np
import pandas as pd

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.mask_utils import to_binary_lv_mask
from inspect_exp015_ef_geometry import compute_diameters_with_geometry
from compare_exp015_diameter_search import search_to_edge
from diagnose_exp015_first_diameter_intersections import inspect_line


CASES = [
    ("patient0182", "ES"),
    ("patient0318", "ES"),
    ("patient0411", "ED"),
]

ORIGINAL_START_PX = 8.0

OUTPUT_DIR = Path(
    "outputs/evaluations/exp015_all_diameter_intersections"
)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_records = []
    interval_records = []

    for patient, phase in CASES:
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
        isotropic_spacing = reference["isotropic_spacing_mm"]

        for index, point in enumerate(reference["sample_points"]):
            normal = (
                reference["edge_points_a"][index] - point
            )
            normal_length = np.linalg.norm(normal)

            if normal_length == 0:
                raise RuntimeError(
                    f"Zero-length normal: {patient} {phase} "
                    f"diameter {index + 1}"
                )

            normal /= normal_length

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
            ) * isotropic_spacing

            diagnostic = inspect_line(
                resized_mask,
                point,
                normal,
            )

            row, col = point
            rounded_row, rounded_col = np.rint(point).astype(int)

            if (
                0 <= rounded_row < resized_mask.shape[0]
                and 0 <= rounded_col < resized_mask.shape[1]
            ):
                center_mask_value = int(
                    resized_mask[rounded_row, rounded_col]
                )
            else:
                center_mask_value = -1

            intervals = diagnostic["intervals"]

            summary_records.append({
                "patient": patient,
                "phase": phase,
                "diameter_index": index + 1,
                "sample_row": float(row),
                "sample_col": float(col),
                "rounded_row": int(rounded_row),
                "rounded_col": int(rounded_col),
                "center_mask_value": center_mask_value,
                "center_interpolated_value": (
                    diagnostic["center_interpolated_value"]
                ),
                "inside_interval_count": len(intervals),
                "original_side_a_px": original_a["distance_px"],
                "original_side_b_px": original_b["distance_px"],
                "original_side_a_status": original_a["status"],
                "original_side_b_status": original_b["status"],
                "original_diameter_mm": original_diameter_mm,
                "isotropic_spacing_mm": isotropic_spacing,
            })

            for interval_index, interval in enumerate(intervals, start=1):
                interval_records.append({
                    "patient": patient,
                    "phase": phase,
                    "diameter_index": index + 1,
                    "interval_index": interval_index,
                    "entry_signed_px": interval["entry_px"],
                    "exit_signed_px": interval["exit_px"],
                    "midpoint_signed_px": interval["midpoint_px"],
                    "width_px": interval["width_px"],
                    "width_mm": (
                        interval["width_px"] * isotropic_spacing
                    ),
                    "contains_sample_center": (
                        interval["entry_px"] <= 0
                        <= interval["exit_px"]
                    ),
                })

    summary_df = pd.DataFrame(summary_records)
    intervals_df = pd.DataFrame(interval_records)

    summary_path = OUTPUT_DIR / "all_20_diameters_summary.csv"
    intervals_path = OUTPUT_DIR / "all_20_diameters_intervals.csv"

    summary_df.to_csv(summary_path, index=False)
    intervals_df.to_csv(intervals_path, index=False)

    print("\nEXP-015 all-20-diameter audit completed.")
    print(f"Summary rows: {len(summary_df)}")
    print(f"Interval rows: {len(intervals_df)}")
    print(f"Summary CSV: {summary_path}")
    print(f"Intervals CSV: {intervals_path}")

    print("\nCentre membership counts:")
    print(
        summary_df.groupby(["patient", "phase"])["center_mask_value"]
        .apply(lambda values: int((values == 1).sum()))
        .to_string()
    )

    print("\nInterval-count distribution:")
    print(
        summary_df["inside_interval_count"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nPer-case diameter summary:")
    print(
        summary_df.groupby(["patient", "phase"]).agg(
            diameters=("diameter_index", "count"),
            mean_intervals=("inside_interval_count", "mean"),
            max_intervals=("inside_interval_count", "max"),
            mean_original_diameter_mm=("original_diameter_mm", "mean"),
        ).to_string()
    )


if __name__ == "__main__":
    main()

