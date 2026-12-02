"""Visualize EXP-015B first-diameter initialization cases.

Diagnostic only. Uses CAMUS ground-truth masks.
Does not modify the original geometry implementation or estimate EF.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "scripts")

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.mask_utils import to_binary_lv_mask
from inspect_exp015_ef_geometry import compute_diameters_with_geometry


CASES = [
    ("patient0182", "ES"),
    ("patient0318", "ES"),
    ("patient0411", "ED"),
]

OUTPUT_DIR = Path(
    "outputs/evaluations/exp015_diameter_search_visualization"
)


def visualize_case(patient, phase, result):
    mask = result["resized_mask"]
    midpoint = result["sample_points"][0]
    endpoint_a = result["edge_points_a"][0]
    endpoint_b = result["edge_points_b"][0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # Full resized LV mask.
    axes[0].imshow(mask, cmap="gray", origin="upper")
    axes[0].contour(
        mask.astype(float),
        levels=[0.5],
        colors="lime",
        linewidths=1,
    )

    axes[0].plot(
        [result["base_point0"][1], result["base_point1"][1]],
        [result["base_point0"][0], result["base_point1"][0]],
        color="yellow",
        linewidth=2,
        label="Detected base",
    )

    axes[0].scatter(
        midpoint[1], midpoint[0],
        color="cyan", s=45, label="First sample",
    )

    axes[0].plot(
        [endpoint_a[1], endpoint_b[1]],
        [endpoint_a[0], endpoint_b[0]],
        color="magenta",
        linewidth=2,
        label="First diameter",
    )

    axes[0].set_title(f"{patient} | {phase} | Full mask")
    axes[0].legend(fontsize=8)

    # Magnified view around the first sample.
    axes[1].imshow(mask, cmap="gray", origin="upper")
    axes[1].contour(
        mask.astype(float),
        levels=[0.5],
        colors="lime",
        linewidths=1.2,
    )

    axes[1].plot(
        [endpoint_a[1], endpoint_b[1]],
        [endpoint_a[0], endpoint_b[0]],
        color="magenta",
        linewidth=2,
        label="First diameter",
    )

    axes[1].scatter(
        midpoint[1], midpoint[0],
        color="cyan", s=65, label="Base midpoint",
        zorder=4,
    )

    axes[1].scatter(
        [endpoint_a[1], endpoint_b[1]],
        [endpoint_a[0], endpoint_b[0]],
        color="red", s=55, marker="x",
        label="8-pixel endpoints",
        zorder=5,
    )

    radius = 30
    center_y, center_x = midpoint

    axes[1].set_xlim(
        center_x - radius, center_x + radius
    )
    axes[1].set_ylim(
        center_y + radius, center_y - radius
    )
    axes[1].set_title("Magnified first-diameter position")
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle(
        f"{patient} | {phase} | "
        f"Original first diameter: "
        f"{result['diameters_mm'][0]:.3f} mm"
    )
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{patient}_{phase}_first_diameter.png"

    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")
    print(f"  Midpoint: {midpoint}")
    print(f"  Endpoint A: {endpoint_a}")
    print(f"  Endpoint B: {endpoint_b}")
    print(
        f"  First diameter: "
        f"{result['diameters_mm'][0]:.3f} mm"
    )


def main():
    for patient, phase in CASES:
        _, labels, spacing = load_camus_frame(
            patient, "4CH", phase
        )

        mask = to_binary_lv_mask(labels).T
        spacing = spacing[::-1]

        result = compute_diameters_with_geometry(
            mask, spacing
        )

        visualize_case(patient, phase, result)

    print("\nEXP-015B visualization completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
