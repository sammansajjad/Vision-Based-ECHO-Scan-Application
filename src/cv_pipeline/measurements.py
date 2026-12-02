
"""Physical measurements of a binary left-ventricular cavity mask."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class LVMeasurements:
    """Measurements extracted from an LV cavity mask."""

    area_mm2: float
    perimeter_mm: float
    equivalent_diameter_mm: float
    centroid_x_mm: float
    centroid_y_mm: float
    bounding_box_width_mm: float
    bounding_box_height_mm: float
    pixel_count: int


def _validate_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Validate a non-empty 2D binary mask and return it as bool."""
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a NumPy array")

    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    if mask.size == 0:
        raise ValueError("mask must not be empty")

    if not (
        np.issubdtype(mask.dtype, np.number)
        or mask.dtype == np.bool_
    ):
        raise TypeError("mask must contain numeric or boolean values")

    if not np.isfinite(mask).all():
        raise ValueError("mask must contain only finite values")

    if not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must be binary, containing only 0 and 1")

    binary_mask = mask.astype(bool)

    if not binary_mask.any():
        raise ValueError("mask contains no LV foreground pixels")

    return binary_mask


def _validate_pixel_spacing(
    pixel_spacing: tuple[float, float],
) -> tuple[float, float]:
    """Validate spacing in NumPy axis order: (axis 0, axis 1)."""
    try:
        spacing = np.asarray(pixel_spacing, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("pixel_spacing must contain two numeric values") from exc

    if spacing.shape != (2,):
        raise ValueError("pixel_spacing must contain exactly two values")

    if not np.isfinite(spacing).all():
        raise ValueError("pixel_spacing must contain finite values")

    if np.any(spacing <= 0):
        raise ValueError("pixel_spacing values must be positive")

    return float(spacing[0]), float(spacing[1])


def measure_lv_cavity(
    mask: np.ndarray,
    pixel_spacing: tuple[float, float],
) -> LVMeasurements:
    """Calculate 2D physical measurements of an LV cavity mask.

    Args:
        mask: Original-resolution binary LV mask (0 = background, 1 = LV).
        pixel_spacing: Physical spacing in millimetres, in NumPy axis order:
            (spacing for axis 0 / rows, spacing for axis 1 / columns).

    Returns:
        LVMeasurements containing area, perimeter, equivalent diameter,
        centroid, bounding-box dimensions, and foreground pixel count.

    Notes:
        The mask should be restored to the original image resolution before
        measurement. Perimeter is estimated using exposed pixel edges.
        This is a grid-based boundary estimate, not a sub-pixel contour.
    """
    binary_mask = _validate_binary_mask(mask)
    spacing_y, spacing_x = _validate_pixel_spacing(pixel_spacing)

    pixel_count = int(binary_mask.sum())

    area_mm2 = pixel_count * spacing_y * spacing_x
    equivalent_diameter_mm = math.sqrt(4.0 * area_mm2 / math.pi)

    rows, columns = np.nonzero(binary_mask)

    centroid_y_mm = float(rows.mean() * spacing_y)
    centroid_x_mm = float(columns.mean() * spacing_x)

    bounding_box_height_mm = float(
        (rows.max() - rows.min() + 1) * spacing_y
    )
    bounding_box_width_mm = float(
        (columns.max() - columns.min() + 1) * spacing_x
    )

    # Count exposed edges. Each exposed edge contributes the physical
    # length of that edge. Image borders are treated as background.
    padded = np.pad(binary_mask, 1, mode="constant", constant_values=False)

    exposed_horizontal_edges = (
        np.count_nonzero(binary_mask & ~padded[:-2, 1:-1])
        + np.count_nonzero(binary_mask & ~padded[2:, 1:-1])
    )

    exposed_vertical_edges = (
        np.count_nonzero(binary_mask & ~padded[1:-1, :-2])
        + np.count_nonzero(binary_mask & ~padded[1:-1, 2:])
    )

    perimeter_mm = float(
        exposed_horizontal_edges * spacing_x
        + exposed_vertical_edges * spacing_y
    )

    return LVMeasurements(
        area_mm2=float(area_mm2),
        perimeter_mm=perimeter_mm,
        equivalent_diameter_mm=float(equivalent_diameter_mm),
        centroid_x_mm=centroid_x_mm,
        centroid_y_mm=centroid_y_mm,
        bounding_box_width_mm=bounding_box_width_mm,
        bounding_box_height_mm=bounding_box_height_mm,
        pixel_count=pixel_count,
    )
