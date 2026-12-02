"""Visualize all first-diameter mask intersections for selected EXP-015 cases.

Diagnostic only. Uses CAMUS ground-truth masks.
Preserves the original CAMUS geometry and intersection calculations.
Does not estimate EF or use model predictions.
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
from compare_exp015_diameter_search import (
    ORIGINAL_START_PX,
    search_to_edge,
)
from diagnose_exp015_first_diameter_intersections import (
    inspect_line,
)


CASES = [
    ("patient0182", "ES"),
    ("patient0318", "ES"),
    ("patient0411", "ED"),
]

OUTPUT_DIR = Path(
    "outputs/evaluations/exp015_first_diameter_intersections_visualization"
)


def point_at_distance(point, normal, distance):
    """Return a point along the signed normal direction."""
    return point + distance * normal


def visualize_case(patient, phase, result):
    mask = result["resized_mask"]
    midpoint = result["sample_points"][0]

    normal = result["edge_points_a"][0] - midpoint
    normal = normal / np.linalg.norm(normal)

    spacing_mm = result["isotropic_spacing_mm"]

    original_a = search_to_edge(
        mask, midpoint, normal,
        ORIGINAL_START_PX, require_inside=False,
    )
    original_b = search_to_edge(
        mask, midpoint, -normal,
        ORIGINAL_START_PX, require_inside=False,
    )

    diagnostic = inspect_line(mask, midpoint, normal)
    intervals = diagnostic["intervals"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Full mask and complete normal line.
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

    line_extent = 2.0 * max(mask.shape)
    line_start = point_at_distance(midpoint, normal, -line_extent)
    line_end = point_at_distance(midpoint, normal, line_extent)

    axes[0].plot(
        [line_start[1], line_end[1]],
        [line_start[0], line_end[0]],
        color="deepskyblue",
        linewidth=1,
        alpha=0.8,
        label="Complete normal line",
    )

    axes[0].scatter(
        midpoint[1], midpoint[0],
        color="cyan", s=55, label="Base midpoint",
        zorder=5,
    )

    # Original CAMUS search endpoints.
    original_endpoint_a = point_at_distance(
        midpoint, normal, original_a["distance_px"]
    )
    original_endpoint_b = point_at_distance(
        midpoint, -normal, original_b["distance_px"]
    )

    axes[0].scatter(
        [original_endpoint_a[1], original_endpoint_b[1]],
        [original_endpoint_a[0], original_endpoint_b[0]],
        color="red", marker="x", s=65,
        label="Original CAMUS endpoints",
        zorder=6,
    )

    # Every interpolated inside interval.
    for index, interval in enumerate(intervals, start=1):
        entry = point_at_distance(
            midpoint, normal, interval["entry_px"]
        )
        exit_point = point_at_distance(
            midpoint, normal, interval["exit_px"]
        )

        axes[0].plot(
            [entry[1], exit_point[1]],
            [entry[0], exit_point[0]],
            linewidth=4,
            alpha=0.9,
            label=f"Interval {index}",
        )

    axes[0].set_title(f"{patient} | {phase} | Full mask")
    axes[0].legend(fontsize=7, loc="best")

    # Magnified base/intersection view.
    axes[1].imshow(mask, cmap="gray", origin="upper")
    axes[1].contour(
        mask.astype(float),
        levels=[0.5],
        colors="lime",
        linewidths=1.2,
    )

    axes[1].plot(
        [result["base_point0"][1], result["base_point1"][1]],
        [result["base_point0"][0], result["base_point1"][0]],
        color="yellow",
        linewidth=2,
        label="Detected base",
    )

    axes[1].plot(
        [line_start[1], line_end[1]],
        [line_start[0], line_end[0]],
        color="deepskyblue",
        linewidth=1,
        alpha=0.8,
        label="Normal line",
    )

    axes[1].scatter(
        midpoint[1], midpoint[0],
        color="cyan", s=65,
        label="Base midpoint",
        zorder=6,
    )

    axes[1].scatter(
        [original_endpoint_a[1], original_endpoint_b[1]],
        [original_endpoint_a[0], original_endpoint_b[0]],
        color="red", marker="x", s=65,
        label="Original CAMUS endpoints",
        zorder=7,
    )

    for index, interval in enumerate(intervals, start=1):
        entry = point_at_distance(
            midpoint, normal, interval["entry_px"]
        )
        exit_point = point_at_distance(
            midpoint, normal, interval["exit_px"]
        )

        axes[1].plot(
            [entry[1], exit_point[1]],
            [entry[0], exit_point[0]],
            linewidth=4,
            label=f"Interval {index}",
        )

        interval_midpoint = (
            entry + exit_point
        ) / 2.0

        axes[1].annotate(
            str(index),
            (interval_midpoint[1], interval_midpoint[0]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
            color="white",
            bbox={"boxstyle": "circle,pad=0.2", "fc": "black"},
        )

    radius = 65
    center_y, center_x = midpoint

    axes[1].set_xlim(
        center_x - radius, center_x + radius
    )
    axes[1].set_ylim(
        center_y + radius, center_y - radius
    )
    axes[1].set_title("Magnified intersections")
    axes[1].legend(fontsize=7, loc="best")

    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    original_diameter_mm = (
        original_a["distance_px"] + original_b["distance_px"]
    ) * spacing_mm

    fig.suptitle(
        f"{patient} | {phase} | "
        f"Original diameter: {original_diameter_mm:.3f} mm | "
        f"Detected intervals: {len(intervals)}"
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / (
        f"{patient}_{phase}_all_intersections.png"
    )

    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"\n{patient} | {phase}")
    print(f"  Saved: {output_path}")
    print(
        f"  Original CAMUS diameter: "
        f"{original_diameter_mm:.3f} mm"
    )

    for index, interval in enumerate(intervals, start=1):
        width_mm = interval["width_px"] * spacing_mm

        print(
            f"  Interval {index}: "
            f"entry={interval['entry_px']:.3f}px, "
            f"exit={interval['exit_px']:.3f}px, "
            f"midpoint={interval['midpoint_px']:.3f}px, "
            f"width={width_mm:.3f}mm"
        )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    print("\nEXP-015 interval visualization completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
