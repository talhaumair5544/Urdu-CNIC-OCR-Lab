"""Synthetic tests for safe, in-memory Urdu OCR background removal."""
import unittest

import numpy as np
from PIL import Image

from ppocrv5_urdu_clean_diagnose import (
    cleanup_variants, crop_height, format_input, whiten_security_pattern,
)


class NastaliqPreprocessingTests(unittest.TestCase):
    def test_crop_only_vertical_areas(self):
        image = Image.new("RGB", (100, 100), (220, 220, 220))
        trimmed = crop_height(image)
        self.assertEqual(trimmed.size, (100, 74))
        self.assertEqual(image.size, (100, 100))

    def test_crop_preserves_source_and_checks_invalid_bounds(self):
        image = Image.new("RGB", (100, 100), "white")
        with self.assertRaises(ValueError):
            crop_height(image, 0.8, 0.1)
        with self.assertRaises(ValueError):
            crop_height(image, 0.01, 0.02)
        self.assertEqual(image.size, (100, 100))

    def test_threshold_removes_only_lighter_pixels(self):
        image = Image.new("L", (2, 1))
        image.putdata([120, 180])
        out = whiten_security_pattern(image, 145)
        self.assertEqual(list(out.convert("L").getdata()), [0, 255])
        self.assertEqual(list(image.getdata()), [120, 180])

    def test_disabled_cleanup_and_invalid_threshold(self):
        image = Image.new("RGB", (30, 20), "white")
        self.assertEqual(whiten_security_pattern(image, 0).size, image.size)
        for threshold in (-1, 255, 500):
            with self.assertRaises(ValueError):
                whiten_security_pattern(image, threshold)

    def test_aspect_ratio_input_pads_and_uses_bgr(self):
        image = Image.new("RGB", (1600, 160), (255, 0, 0))
        data, width = format_input(image, np, Image)
        self.assertEqual(width, 480)
        self.assertEqual(data.shape, (1, 3, 48, 480))
        self.assertEqual(data.dtype, np.float32)
        self.assertAlmostEqual(float(data[0, 0, 0, 0]), -1.0, places=5)
        self.assertAlmostEqual(float(data[0, 2, 0, 0]), 1.0, places=5)

    def test_wide_stretch_has_exact_width(self):
        image = Image.new("RGB", (1600, 160), "black")
        for width in (960, 1280):
            data, chosen = format_input(image, np, Image, width)
            self.assertEqual((chosen, data.shape), (width, (1, 3, 48, width)))
        with self.assertRaises(ValueError):
            format_input(image, np, Image, output_width=1000)

    def test_diagnostic_presents_individual_unjoined_candidates(self):
        image = Image.new("RGB", (1600, 160), (245, 245, 245))
        variants = list(cleanup_variants(image))
        self.assertEqual(len(variants), 9)
        self.assertEqual(variants[0][0], "01_original_ratio")
        self.assertEqual(variants[-2][0], "08_tight_bw145_tile1_width640")
        self.assertEqual(variants[-1][0], "08_tight_bw145_tile2_width640")
        self.assertEqual(variants[-1][2], 640)
        self.assertEqual(image.size, (1600, 160))


if __name__ == "__main__":
    unittest.main()
