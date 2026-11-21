"""Model-free regression tests for privacy-preserving PP-OCRv5 experiments."""
import unittest

import numpy as np
from PIL import Image

from ppocrv5_urdu_diagnose import (
    decode_model_output, preprocess_stretched, tile_boxes, variants_for_image,
)


class PaddleUrduLongLineTests(unittest.TestCase):
    def test_two_tiles_are_right_to_left_with_overlap(self):
        boxes = tile_boxes(1200, 100, 2)
        self.assertEqual(boxes, [
            (1, (552, 0, 1200, 100)),
            (2, (0, 0, 648, 100)),
        ])
        self.assertGreater(boxes[1][1][2], boxes[0][1][0])

    def test_three_tiles_have_all_image_covered(self):
        boxes = tile_boxes(1200, 100, 3)
        self.assertEqual(boxes[0], (1, (768, 0, 1200, 100)))
        self.assertEqual(boxes[1], (2, (368, 0, 832, 100)))
        self.assertEqual(boxes[2], (3, (0, 0, 432, 100)))
        self.assertTrue(boxes[2][1][2] > boxes[1][1][0])
        self.assertTrue(boxes[1][1][2] > boxes[0][1][0])

    def test_reject_invalid_geometry(self):
        for n in (0, 1, 4):
            with self.assertRaises(ValueError):
                tile_boxes(1200, 100, n)
        with self.assertRaises(ValueError):
            tile_boxes(1200, 100, 2, overlap_fraction=0.3)
        with self.assertRaises(ValueError):
            tile_boxes(2, 1, 2)

    def test_stretched_tensor_is_bgr_and_normalized(self):
        im = Image.new("RGB", (500, 50), (255, 0, 0))
        data = preprocess_stretched(im, 960, np, Image)
        self.assertEqual(data.shape, (1, 3, 48, 960))
        self.assertEqual(data.dtype, np.float32)
        self.assertAlmostEqual(float(data[0, 0, 0, 0]), -1, places=5)
        self.assertAlmostEqual(float(data[0, 1, 0, 0]), -1, places=5)
        self.assertAlmostEqual(float(data[0, 2, 0, 0]), 1, places=5)
        with self.assertRaises(ValueError):
            preprocess_stretched(im, 312, np, Image)

    def test_all_diagnostic_variants_present(self):
        im = Image.new("RGB", (1200, 120), "white")
        results = list(variants_for_image(im, np, Image))
        self.assertEqual(len(results), 7)
        self.assertEqual(results[0][0], "full_original_ratio")
        self.assertEqual(results[1][0], "whole_line_stretch_960")
        self.assertEqual(results[2][0], "tiles2_rtl_part1")
        self.assertEqual(results[-1][0], "tiles3_rtl_part3")

    def test_decode_output_fake_model_classes(self):
        # [batch=1, steps=5, classes=3]: blank, kaf, che.
        logits = np.zeros((1, 5, 3), dtype=np.float32)
        for step, index in enumerate((0, 1, 1, 0, 2)):
            logits[0, step, index] = 1.0
        output = decode_model_output([logits], np, ["ک", "چ"])
        self.assertEqual(output, "چک")


if __name__ == "__main__":
    unittest.main()
