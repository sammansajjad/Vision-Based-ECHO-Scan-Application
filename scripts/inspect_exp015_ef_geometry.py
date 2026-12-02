
"""Inspect CAMUS Simpson-style LV geometry on ground-truth masks.

Diagnostic only. Does not estimate EF or use model predictions.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from PIL.Image import Resampling
from skimage.measure import find_contours

from cv_pipeline.camus_adapter import load_camus_frame
from cv_pipeline.mask_utils import to_binary_lv_mask


PATIENT_ID = "patient0001"
VIEW = "4CH"
PHASES = ("ED", "ES")

OUTPUT_DIR = Path("outputs/evaluations/exp015_ef_geometry")


def resize_image(image, size, resample=Resampling.NEAREST):
    return np.array(
        Image.fromarray(image).resize(
            size,
            resample=resample,
        )
    )


def resize_image_to_isotropic(image, spacing):
    scaling = np.array(spacing, dtype=float) / min(spacing)

    new_height, new_width = (
        np.array(image.shape) * scaling
    ).round().astype(int)

    resized = resize_image(
        image,
        (new_width, new_height),
        resample=Resampling.NEAREST,
    )

    return resized, min(spacing)


def distance_to_edge(segmentation, point, normal):
    distance = 8.0

    while True:
        position = point + distance * normal
        y, x = np.round(position).astype(int)

        if (
            y < 0
            or y >= segmentation.shape[0]
            or x < 0
            or x >= segmentation.shape[1]
        ):
            raise RuntimeError(
                "Diameter search reached image boundary."
            )

        if segmentation[y, x] == 0:
            return distance

        distance += 0.5


def distance_line_to_points(point0, point1, points):
    """Calculate perpendicular distances to a 2D line."""

    if len(points) == 0:
        return np.array([])

    direction = point1 - point0
    line_length = np.linalg.norm(direction)

    if line_length < 1e-8:
        return np.full(len(points), np.inf)

    differences = point0 - points

    cross_product = (
        direction[0] * differences[:, 1]
        - direction[1] * differences[:, 0]
    )

    return np.absolute(cross_product) / line_length


def angle_to_point(reference, moving_points):
    difference = moving_points - reference

    return np.abs(
        np.degrees(
            np.arctan2(
                difference[:, 0],
                difference[:, 1],
            )
        )
    )


def compute_diameters_with_geometry(segmentation, spacing):
    """Diagnostic copy of the CAMUS diameter algorithm."""

    segmentation, isotropic_spacing = resize_image_to_isotropic(
        segmentation.astype(np.uint8),
        spacing,
    )

    contours = find_contours(
        segmentation.astype(float),
        0.5,
    )

    if len(contours) != 1:
        raise ValueError(
            f"Expected one contour, found {len(contours)}"
        )

    contour = contours[0]

    best_length = 0.0
    best_i = None
    best_j = None

    for point_idx in range(2, len(contour)):
        previous_points = contour[:point_idx]

        angles = angle_to_point(
            contour[point_idx],
            previous_points,
        )

        for acute_idx in np.nonzero(angles <= 45)[0]:
            intermediate = contour[
                acute_idx + 1:point_idx
            ]

            distances = distance_line_to_points(
                contour[point_idx],
                contour[acute_idx],
                intermediate,
            )

            if np.all(distances <= 8):
                length = np.linalg.norm(
                    contour[point_idx] - contour[acute_idx]
                )

                if best_length < length:
                    best_length = length
                    best_i = point_idx
                    best_j = acute_idx

    if best_i is None or best_j is None:
        raise RuntimeError(
            "Could not identify the base line."
        )

    base_point0 = contour[best_j]
    base_point1 = contour[best_i]

    midpoint_index = int(
        best_j + round((best_i - best_j) / 2)
    )

    midpoint = contour[midpoint_index]

    apex_index = int(
        np.argmax(
            np.linalg.norm(
                contour - midpoint,
                axis=1,
            )
        )
    )

    apex = contour[apex_index]

    direction = apex - midpoint
    normal = np.array(
        [-direction[1], direction[0]],
        dtype=float,
    )

    normal_length = np.linalg.norm(normal)

    if normal_length == 0:
        raise RuntimeError(
            "Detected zero-length long axis."
        )

    normal /= normal_length

    diameters = []
    sample_points = []
    edge_points_a = []
    edge_points_b = []

    for fraction in np.linspace(
        0,
        1,
        20,
        endpoint=False,
    ):
        point = midpoint + direction * fraction

        distance_a = distance_to_edge(
            segmentation,
            point,
            normal,
        )

        distance_b = distance_to_edge(
            segmentation,
            point,
            -normal,
        )

        edge_a = point + distance_a * normal
        edge_b = point - distance_b * normal

        diameters.append(
            (distance_a + distance_b)
            * isotropic_spacing
        )

        sample_points.append(point)
        edge_points_a.append(edge_a)
        edge_points_b.append(edge_b)

    step_size = (
        np.linalg.norm(direction)
        * isotropic_spacing
        / 20
    )

    return {
        "contour": contour,
        "base_point0": base_point0,
        "base_point1": base_point1,
        "midpoint": midpoint,
        "apex": apex,
        "sample_points": np.asarray(sample_points),
        "edge_points_a": np.asarray(edge_points_a),
        "edge_points_b": np.asarray(edge_points_b),
        "diameters_mm": np.asarray(diameters),
        "step_size_mm": float(step_size),
        "isotropic_spacing_mm": float(isotropic_spacing),
        "resized_mask": segmentation,
    }


def visualize_geometry(image, mask, result, phase, spacing):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7),
    )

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
        f"{PATIENT_ID} | {VIEW} | {phase} | Original geometry"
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
        [p0[1], p1[1]],
        [p0[0], p1[0]],
        color="yellow",
        linewidth=2,
        label="Detected base",
    )

    axes[1].plot(
        [midpoint[1], apex[1]],
        [midpoint[0], apex[0]],
        color="cyan",
        linewidth=2,
        label="Long axis",
    )

    axes[1].scatter(
        midpoint[1],
        midpoint[0],
        color="yellow",
        s=55,
        label="Base midpoint",
    )

    axes[1].scatter(
        apex[1],
        apex[0],
        color="red",
        s=65,
        marker="x",
        label="Apex",
    )

    for a, b in zip(
        result["edge_points_a"],
        result["edge_points_b"],
    ):
        axes[1].plot(
            [a[1], b[1]],
            [a[0], b[0]],
            color="magenta",
            linewidth=1.0,
        )

    axes[1].set_title(
        "CAMUS geometry: base, apex and 20 diameters"
    )

    axes[1].legend(
        loc="best",
        fontsize=8,
    )

    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle(
        f"{PATIENT_ID} | {phase} | "
        f"Spacing={spacing[0]:.4f}, "
        f"{spacing[1]:.4f} mm"
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / f"{PATIENT_ID}_{VIEW}_{phase}.png"
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\n{phase}")
    print(f"  Base endpoints: {p0} and {p1}")
    print(f"  Base midpoint: {midpoint}")
    print(f"  Apex: {apex}")

    print(
        f"  Long-axis length: "
        f"{result['step_size_mm'] * 20:.3f} mm"
    )

    print(
        f"  Mean diameter: "
        f"{result['diameters_mm'].mean():.3f} mm"
    )

    print(
        f"  Diameter range: "
        f"{result['diameters_mm'].min():.3f}–"
        f"{result['diameters_mm'].max():.3f} mm"
    )

    print(f"  Saved: {output_path}")


def main():
    for phase in PHASES:
        image_input, original_labels, spacing = load_camus_frame(
            PATIENT_ID,
            VIEW,
            phase,
        )

        # Match the SimpleITK array orientation used by the CAMUS notebook.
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

        visualize_geometry(
            image,
            mask,
            result,
            phase,
            spacing,
        )

    print("\nEXP-015 geometry inspection completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

