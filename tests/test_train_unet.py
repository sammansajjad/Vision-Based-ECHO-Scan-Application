
import os
import tempfile
import unittest
from dataclasses import asdict

import torch

from cv_pipeline.augmentation import AugmentationConfig
from scripts.train_unet import load_best_dice, sample_weighted_mean_loss


class TestSampleWeightedMeanLoss(unittest.TestCase):

    def test_unequal_batch_sizes_are_weighted_correctly(self):
        batch_losses = [
            (0.4, 6),
            (0.8, 2),
        ]

        result = sample_weighted_mean_loss(batch_losses)

        # (0.4 * 6 + 0.8 * 2) / 8 = 0.5
        self.assertAlmostEqual(result, 0.5)

    def test_equal_batch_sizes_match_arithmetic_mean(self):
        batch_losses = [
            (0.2, 2),
            (0.6, 2),
        ]

        result = sample_weighted_mean_loss(batch_losses)

        self.assertAlmostEqual(result, 0.4)

    def test_single_batch_returns_its_loss(self):
        batch_losses = [(0.35, 4)]

        result = sample_weighted_mean_loss(batch_losses)

        self.assertAlmostEqual(result, 0.35)

    def test_empty_batch_list_raises_error(self):
        with self.assertRaises(ValueError):
            sample_weighted_mean_loss([])

    def test_zero_batch_size_raises_error(self):
        batch_losses = [
            (0.4, 4),
            (0.8, 0),
        ]

        with self.assertRaises(ValueError):
            sample_weighted_mean_loss(batch_losses)

    def test_negative_batch_size_raises_error(self):
        batch_losses = [
            (0.4, 4),
            (0.8, -2),
        ]

        with self.assertRaises(ValueError):
            sample_weighted_mean_loss(batch_losses)


class TestLoadBestDice(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.checkpoint_path = os.path.join(
            self.temp_dir.name,
            "checkpoint.pth",
        )

        self.default_config = AugmentationConfig()
        self.scale_off_config = AugmentationConfig(
            scale_range=(1.0, 1.0)
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def save_checkpoint(self, checkpoint):
        torch.save(checkpoint, self.checkpoint_path)

    def make_checkpoint(
        self,
        *,
        dice=0.85,
        validation_protocol="full_validation",
        augment=True,
        augment_config=None,
    ):
        return {
            "val_metrics": {"dice": dice},
            "validation_protocol": validation_protocol,
            "augment": augment,
            "augment_config": (
                asdict(augment_config)
                if augment_config is not None
                else None
            ),
        }

    def test_loads_matching_default_augmentation_checkpoint(self):
        checkpoint = self.make_checkpoint(
            dice=0.87,
            augment=True,
            augment_config=self.default_config,
        )
        self.save_checkpoint(checkpoint)

        result = load_best_dice(
            self.checkpoint_path,
            "full_validation",
            augment=True,
            augment_config=self.default_config,
        )

        self.assertAlmostEqual(result, 0.87)

    def test_loads_legacy_augmented_checkpoint_without_config_field(self):
        checkpoint = self.make_checkpoint(
            dice=0.86,
            augment=True,
            augment_config=self.default_config,
        )

        # Simulate an older EXP-012 checkpoint.
        del checkpoint["augment_config"]

        self.save_checkpoint(checkpoint)

        result = load_best_dice(
            self.checkpoint_path,
            "full_validation",
            augment=True,
            augment_config=self.default_config,
        )

        self.assertAlmostEqual(result, 0.86)

    def test_rejects_default_config_when_scale_off_is_expected(self):
        checkpoint = self.make_checkpoint(
            dice=0.87,
            augment=True,
            augment_config=self.default_config,
        )
        self.save_checkpoint(checkpoint)

        result = load_best_dice(
            self.checkpoint_path,
            "full_validation",
            augment=True,
            augment_config=self.scale_off_config,
        )

        self.assertEqual(result, -1.0)

    def test_rejects_scale_off_config_when_default_is_expected(self):
        checkpoint = self.make_checkpoint(
            dice=0.87,
            augment=True,
            augment_config=self.scale_off_config,
        )
        self.save_checkpoint(checkpoint)

        result = load_best_dice(
            self.checkpoint_path,
            "full_validation",
            augment=True,
            augment_config=self.default_config,
        )

        self.assertEqual(result, -1.0)

    def test_rejects_different_validation_protocol(self):
        checkpoint = self.make_checkpoint(
            dice=0.87,
            validation_protocol="limited_validation_2_batches",
            augment=True,
            augment_config=self.default_config,
        )
        self.save_checkpoint(checkpoint)

        result = load_best_dice(
            self.checkpoint_path,
            "full_validation",
            augment=True,
            augment_config=self.default_config,
        )

        self.assertEqual(result, -1.0)

    def test_rejects_different_augmentation_setting(self):
        checkpoint = self.make_checkpoint(
            dice=0.87,
            augment=True,
            augment_config=self.default_config,
        )
        self.save_checkpoint(checkpoint)

        result = load_best_dice(
            self.checkpoint_path,
            "full_validation",
            augment=False,
            augment_config=None,
        )

        self.assertEqual(result, -1.0)

    def test_missing_checkpoint_returns_negative_one(self):
        result = load_best_dice(
            os.path.join(self.temp_dir.name, "missing.pth"),
            "full_validation",
            augment=True,
            augment_config=self.default_config,
        )

        self.assertEqual(result, -1.0)


if __name__ == "__main__":
    unittest.main()
