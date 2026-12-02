"""Export every interpolated inside interval along each first-diameter line."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.mask_utils import to_binary_lv_mask
from inspect_exp015_ef_geometry import compute_diameters_with_geometry
from diagnose_exp015_first_diameter_intersections import (
    inspect_line,
    PATIENTS,
    PHASES,
)

OUTPUT_DIR = Path(
    "outputs/evaluations/exp015_first_diameter_intersections"
)


def main():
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

            point = reference["sample_points"][0]
            normal = reference["edge_points_a"][0] - point
            normal /= np.linalg.norm(normal)

            result = inspect_line(
                reference["resized_mask"],
                point,
                normal,
            )

            scale = reference["isotropic_spacing_mm"]

            for interval_index, interval in enumerate(
                result["intervals"],
                start=1,
            ):
                records.append({
                    "patient": patient,
                    "phase": phase,
                    "interval_index": interval_index,
                    "entry_signed_px": interval["entry_px"],
                    "exit_signed_px": interval["exit_px"],
                    "midpoint_signed_px": interval["midpoint_px"],
                    "width_px": interval["width_px"],
                    "entry_signed_mm": interval["entry_px"] * scale,
                    "exit_signed_mm": interval["exit_px"] * scale,
                    "midpoint_signed_mm": interval["midpoint_px"] * scale,
                    "width_mm": interval["width_px"] * scale,
                })

    df = pd.DataFrame(records)

    output_path = OUTPUT_DIR / "all_first_diameter_intervals.csv"
    df.to_csv(output_path, index=False)

    print("\nAll-interval inspection completed.")
    print(f"Total intervals: {len(df)}")
    print(f"CSV saved: {output_path}")

    selected = df[
        (
            (df["patient"] == "patient0182")
            & (df["phase"] == "ES")
        )
        | (
            (df["patient"] == "patient0318")
            & (df["phase"] == "ES")
        )
        | (
            (df["patient"] == "patient0411")
            & (df["phase"] == "ED")
        )
    ]

    print("\nDetailed intervals for the three 4.928 mm cases:")
    if selected.empty:
        print("No intervals found.")
    else:
        print(
            selected[
                [
                    "patient",
                    "phase",
                    "interval_index",
                    "entry_signed_px",
                    "exit_signed_px",
                    "midpoint_signed_px",
                    "width_px",
                    "width_mm",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
