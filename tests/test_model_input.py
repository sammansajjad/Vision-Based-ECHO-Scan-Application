
import unittest

import numpy as np

from cv_pipeline.model_input import (
    GeometryTransform,
    restore_mask_to_original,
    transform_image,
    transform_image_and_mask,
)


class TestTransformImage(unittest.TestCase):
    def test_preserves_aspect_ratio_and_records_geometry(self):
        image = np.ones((400, 300), dtype=np.float32)

        result, geometry = transform_image(image, (256, 256))

        self.assertEqual(result.shape, (256, 256))
        self.assertEqual(geometry.resized_height, 256)
        self.assertEqual(geometry.resized_width, 192)
        self.assertEqual(geometry.pad_left, 32)
        self.assertEqual(geometry.pad_right, 32)
        self.assertEqual(geometry.pad_top, 0)
        self.assertEqual(geometry.pad_bottom, 0)

    def test_rejects_invalid_image(self):
        with self.assertRaises(ValueError):
            transform_image(np.empty((0, 3)))

    def test_rejects_invalid_target_size(self):
        with self.assertRaises(ValueError):
            transform_image(np.ones((5, 5)), (0, 256))


class TestTransformImageAndMask(unittest.TestCase):
    def test_image_and_mask_share_geometry(self):
        image = np.arange(12 * 8, dtype=np.float32).reshape(12, 8)
        mask = np.zeros((12, 8), dtype=np.uint8)
        mask[3:9, 2:6] = 1
        original_mask = mask.copy()

        transformed_image, transformed_mask, geometry = (
            transform_image_and_mask(image, mask, (16, 16))
        )

        self.assertEqual(transformed_image.shape, (16, 16))
        self.assertEqual(transformed_mask.shape, (16, 16))
        self.assertIsInstance(geometry, GeometryTransform)
        np.testing.assert_array_equal(mask, original_mask)
        self.assertTrue(
            set(np.unique(transformed_mask)).issubset({0, 1})
        )

        # Padding is background and must be consistent with the geometry.
        if geometry.pad_top:
            self.assertTrue(
                np.all(transformed_mask[:geometry.pad_top, :] == 0)
            )
        if geometry.pad_bottom:
            self.assertTrue(
                np.all(transformed_mask[-geometry.pad_bottom:, :] == 0)
            )
        if geometry.pad_left:
            self.assertTrue(
                np.all(transformed_mask[:, :geometry.pad_left] == 0)
            )
        if geometry.pad_right:
            self.assertTrue(
                np.all(transformed_mask[:, -geometry.pad_right:] == 0)
            )

    def test_rejects_mismatched_shapes(self):
        image = np.ones((8, 8), dtype=np.float32)
        mask = np.zeros((7, 8), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "same spatial dimensions"):
            transform_image_and_mask(image, mask)

    def test_rejects_non_binary_mask(self):
        image = np.ones((8, 8), dtype=np.float32)
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[0, 0] = 2

        with self.assertRaisesRegex(ValueError, "binary"):
            transform_image_and_mask(image, mask)


class TestRestoreMaskToOriginal(unittest.TestCase):

    def test_restores_original_dimensions_and_binary_values(self):
        image = np.ones((400, 300), dtype=np.float32)
        mask = np.zeros((400, 300), dtype=np.uint8)
        mask[100:300, 75:225] = 1

        _, transformed_mask, geometry = transform_image_and_mask(
            image, mask, (256, 256)
        )

        restored = restore_mask_to_original(transformed_mask, geometry)

        self.assertEqual(restored.shape, mask.shape)
        self.assertEqual(restored.dtype, np.uint8)
        self.assertTrue(set(np.unique(restored)).issubset({0, 1}))

    def test_handles_odd_padding(self):
        image = np.ones((5, 3), dtype=np.float32)
        mask = np.zeros((5, 3), dtype=np.uint8)
        mask[1:4, 1:2] = 1

        _, transformed_mask, geometry = transform_image_and_mask(
            image, mask, (8, 8)
        )

        self.assertEqual(geometry.pad_left, 1)
        self.assertEqual(geometry.pad_right, 2)

        restored = restore_mask_to_original(transformed_mask, geometry)

        self.assertEqual(restored.shape, mask.shape)
        self.assertTrue(set(np.unique(restored)).issubset({0, 1}))

    def test_rejects_wrong_model_input_dimensions(self):
        mask = np.zeros((64, 64), dtype=np.uint8)
        geometry = GeometryTransform(
            original_height=10,
            original_width=10,
            resized_height=10,
            resized_width=10,
            pad_top=0,
            pad_bottom=0,
            pad_left=0,
            pad_right=0,
            target_height=32,
            target_width=32,
        )

        with self.assertRaisesRegex(
            ValueError, "inconsistent vertical dimensions"
        ):
            restore_mask_to_original(mask, geometry)

    def test_rejects_non_binary_mask(self):
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[0, 0] = 2

        geometry = GeometryTransform(
            original_height=8,
            original_width=8,
            resized_height=8,
            resized_width=8,
            pad_top=0,
            pad_bottom=0,
            pad_left=0,
            pad_right=0,
            target_height=8,
            target_width=8,
        )

        with self.assertRaisesRegex(ValueError, "binary"):
            restore_mask_to_original(mask, geometry)

    def test_rejects_negative_padding(self):
        mask = np.zeros((8, 8), dtype=np.uint8)

        geometry = GeometryTransform(
            original_height=8,
            original_width=8,
            resized_height=8,
            resized_width=8,
            pad_top=-1,
            pad_bottom=1,
            pad_left=0,
            pad_right=0,
            target_height=8,
            target_width=8,
        )

        with self.assertRaisesRegex(
            ValueError, "pad_top must be a non-negative integer"
        ):
            restore_mask_to_original(mask, geometry)

    def test_rejects_inconsistent_horizontal_dimensions(self):
        mask = np.zeros((8, 8), dtype=np.uint8)

        geometry = GeometryTransform(
            original_height=8,
            original_width=8,
            resized_height=8,
            resized_width=7,
            pad_top=0,
            pad_bottom=0,
            pad_left=0,
            pad_right=0,
            target_height=8,
            target_width=8,
        )

        with self.assertRaisesRegex(
            ValueError, "inconsistent horizontal dimensions"
        ):
            restore_mask_to_original(mask, geometry)

    def test_rejects_invalid_original_dimensions(self):
        mask = np.zeros((8, 8), dtype=np.uint8)

        geometry = GeometryTransform(
            original_height=0,
            original_width=8,
            resized_height=8,
            resized_width=8,
            pad_top=0,
            pad_bottom=0,
            pad_left=0,
            pad_right=0,
            target_height=8,
            target_width=8,
        )

        with self.assertRaisesRegex(
            ValueError, "original_height must be a positive integer"
        ):
            restore_mask_to_original(mask, geometry)


if __name__ == "__main__":
    unittest.main()
