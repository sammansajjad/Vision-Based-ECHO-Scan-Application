
import unittest

from scripts.train_unet import sample_weighted_mean_loss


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


if __name__ == "__main__":
    unittest.main()
