"""Validate experimental input shapes without downloading or running private models."""
import unittest
from utrnet_large_infer import (
    SUPPORTED_WIDTHS,
    prepare_model_options,
    select_benchmark_widths,
)


class WidthBenchmarkContractTests(unittest.TestCase):
    def test_original_configuration_unchanged(self):
        self.assertEqual(prepare_model_options(180).imgW, 400)
        self.assertEqual(select_benchmark_widths(), [400])

    def test_compared_widths_are_ordered_with_original_first(self):
        self.assertEqual(
            select_benchmark_widths(400, [320, 256]),
            [400, 320, 256],
        )
        self.assertEqual(
            select_benchmark_widths(320, [256, 400]),
            [400, 256],
        )

    def test_all_widths_are_multiple_of_eight(self):
        self.assertTrue(all(w % 8 == 0 for w in SUPPORTED_WIDTHS))
        self.assertEqual(prepare_model_options(180, 320).imgW, 320)

    def test_invalid_widths_rejected(self):
        for value in (0, 123, 500):
            with self.assertRaises(ValueError):
                select_benchmark_widths(value)
            with self.assertRaises(ValueError):
                prepare_model_options(180, value)
        with self.assertRaises(ValueError):
            select_benchmark_widths(400, [320, 123])
        with self.assertRaises(ValueError):
            select_benchmark_widths(400, [320, 320])


if __name__ == "__main__":
    unittest.main()
