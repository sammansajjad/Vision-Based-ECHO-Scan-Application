"""Batch inspection of CAMUS Simpson-style LV geometry.

Ground-truth masks only. Diagnostic inspection; does not estimate EF.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.mask_utils import to_binary_lv_mask
from inspect_exp015_ef_geometry import compute_diameters_with_geometry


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

VIEW = "4CH"
PHASES = ("ED", "ES")

OUTPUT_DIR = Path(
    "outputs/evaluations/exp015_ef_geometry_batch"
)


def save_visualization(patient_id, phase, image, mask, result, spacing):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    axes[0].imshow(image, cmap="gray")
    axes[0].imshow(
        np.ma.masked_where(mask == 0, mask),
        cmap="Greens",
        alpha=0.30,
    )
    axes[0].contour(
        mask.astype(float),
        levels=[0.5],
        colors="lime",
        linewidths=1.3,
    )
    axes[0].set_title(
        f"{patient_id} | {phase} | Original geometry"
    )

    axes[1].imshow(
        result["resized_mask"],
        cmap="gray",
        origin="upper",
    )

    p0 = result["base_point0"]
    p1 = result["base_point1"]
    midpoint = result["midpoint"]
    apex = result["apex"]

    axes[1].plot(
        [p0[1], p1[1]], [p0[0], p1[0]],
        color="yellow", linewidth=2, label="Detected base",
    )
    axes[1].plot(
        [midpoint[1], apex[1]], [midpoint[0], apex[0]],
        color="cyan", linewidth=2, label="Long axis",
    )
    axes[1].scatter(
        midpoint[1], midpoint[0],
        color="yellow", s=55, label="Base midpoint",
    )
    axes[1].scatter(
        apex[1], apex[0],
        color="red", s=65, marker="x", label="Apex",
    )

    for a, b in zip(
        result["edge_points_a"],
        result["edge_points_b"],
    ):
        axes[1].plot(
            [a[1], b[1]], [a[0], b[0]],
            color="magenta", linewidth=1,
        )

    axes[1].set_title("Detected base, apex and 20 diameters")
    axes[1].legend(loc="best", fontsize=8)

    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle(
        f"{patient_id} | {VIEW} | {phase} | "
        f"Spacing={spacing[0]:.4f}, {spacing[1]:.4f} mm"
    )
    fig.tight_layout()

    output_path = OUTPUT_DIR / f"{patient_id}_{VIEW}_{phase}.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return output_path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    successful = 0
    failed = 0

    for patient_id in PATIENTS:
        print(f"\n{'=' * 55}")
        print(f"Patient: {patient_id}")
        print("=" * 55)

        for phase in PHASES:
            print(f"\n  Processing {phase}...")

            row = {
                "patient": patient_id,
                "view": VIEW,
                "phase": phase,
                "status": "FAILED",
                "error": "",
            }

            try:
                image_input, original_labels, spacing = load_camus_frame(
                    patient_id,
                    VIEW,
                    phase,
                )

                # Match the SimpleITK orientation used by CAMUS notebook.
                image = np.asarray(image_input.image).T
                mask = to_binary_lv_mask(original_labels).T
                spacing = spacing[::-1]

                if image.shape != mask.shape:
                    raise ValueError(
                        f"Image/mask shape mismatch: "
                        f"{image.shape} vs {mask.shape}"
                    )

                result = compute_diameters_with_geometry(
                    mask,
                    spacing,
                )

                output_path = save_visualization(
                    patient_id,
                    phase,
                    image,
                    mask,
                    result,
                    spacing,
                )

                long_axis = result["step_size_mm"] * 20
                diameters = result["diameters_mm"]

                row.update({
                    "status": "SUCCESS",
                    "spacing_axis0_mm": float(spacing[0]),
                    "spacing_axis1_mm": float(spacing[1]),
                    "long_axis_mm": float(long_axis),
                    "mean_diameter_mm": float(diameters.mean()),
                    "min_diameter_mm": float(diameters.min()),
                    "max_diameter_mm": float(diameters.max()),
                    "base_point0": str(result["base_point0"].tolist()),
                    "base_point1": str(result["base_point1"].tolist()),
                    "midpoint": str(result["midpoint"].tolist()),
                    "apex": str(result["apex"].tolist()),
                    "visualization": str(output_path),
                })

                successful += 1

                print(f"    Long axis: {long_axis:.3f} mm")
                print(f"    Mean diameter: {diameters.mean():.3f} mm")
                print(
                    f"    Diameter range: "
                    f"{diameters.min():.3f}–{diameters.max():.3f} mm"
                )
                print(f"    Saved: {output_path}")

            except Exception as exc:
                failed += 1
                row["error"] = f"{type(exc).__name__}: {exc}"
                print(f"    FAILED: {row['error']}")

            summary_rows.append(row)

    csv_path = OUTPUT_DIR / "geometry_summary.csv"

    fieldnames = [
        "patient", "view", "phase", "status", "error",
        "spacing_axis0_mm", "spacing_axis1_mm",
        "long_axis_mm", "mean_diameter_mm",
        "min_diameter_mm", "max_diameter_mm",
        "base_point0", "base_point1", "midpoint", "apex",
        "visualization",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n{'=' * 55}")
    print("EXP-015 batch geometry inspection completed.")
    print(f"Patients attempted: {len(PATIENTS)}")
    print(f"Phase cases attempted: {len(summary_rows)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Summary CSV: {csv_path}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()