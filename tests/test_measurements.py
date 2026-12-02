
import unittest

import numpy as np

from cv_pipeline.measurements import measure_lv_cavity


class TestLVMeasurements(unittest.TestCase):

    def test_rectangular_mask_measurements(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:6, 3:8] = 1

        result = measure_lv_cavity(mask, (0.5, 0.5))

        self.assertEqual(result.pixel_count, 20)
        self.assertAlmostEqual(result.area_mm2, 5.0)
        self.assertAlmostEqual(result.perimeter_mm, 9.0)
        self.assertAlmostEqual(result.centroid_x_mm, 2.5)
        self.assertAlmostEqual(result.centroid_y_mm, 1.75)
        self.assertAlmostEqual(result.bounding_box_width_mm, 2.5)
        self.assertAlmostEqual(result.bounding_box_height_mm, 2.0)

    def test_anisotropic_pixel_spacing(self):
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:3, 1:4] = 1

        result = measure_lv_cavity(mask, (0.5, 1.0))

        self.assertEqual(result.pixel_count, 6)
        self.assertAlmostEqual(result.area_mm2, 3.0)
        self.assertAlmostEqual(result.bounding_box_width_mm, 3.0)
        self.assertAlmostEqual(result.bounding_box_height_mm, 1.0)
        self.assertAlmostEqual(result.perimeter_mm, 8.0)

    def test_boolean_mask_is_supported(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[1:3, 1:3] = True

        result = measure_lv_cavity(mask, (1.0, 1.0))

        self.assertEqual(result.pixel_count, 4)
        self.assertAlmostEqual(result.area_mm2, 4.0)

    def test_empty_mask_is_rejected(self):
        mask = np.zeros((5, 5), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "no LV foreground"):
            measure_lv_cavity(mask, (1.0, 1.0))

    def test_non_binary_mask_is_rejected(self):
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:3, 1:3] = 2

        with self.assertRaisesRegex(ValueError, "binary"):
            measure_lv_cavity(mask, (1.0, 1.0))

    def test_non_2d_mask_is_rejected(self):
        mask = np.zeros((5, 5, 1), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "2D"):
            measure_lv_cavity(mask, (1.0, 1.0))

    def test_invalid_pixel_spacing_is_rejected(self):
        mask = np.ones((3, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            measure_lv_cavity(mask, (0.0, 1.0))

        with self.assertRaises(ValueError):
            measure_lv_cavity(mask, (1.0,))

        with self.assertRaises(ValueError):
            measure_lv_cavity(mask, (1.0, np.nan))


if __name__ == "__main__":
    unittest.main()
