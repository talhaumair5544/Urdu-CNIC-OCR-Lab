"""Indra Nastaliq cleanup comparisons; all synthetic, no CNIC images or weights."""
import unittest

import numpy as np
from PIL import Image

from indra_urdu_diagnose import (
    make_variants, prepare_variant, recognition_from_outputs,
)
from indra_urdu_onnx import prepare_ink


class IndraUrduDiagnosticTests(unittest.TestCase):
    def test_candidates_have_stable_names_and_unmerged_tiles(self):
        img = Image.new("RGB", (1650, 178), "white")
        variants = list(make_variants(img))
        self.assertEqual(len(variants), 9)
        self.assertEqual(variants[0][0], "01_full_original")
        self.assertEqual(variants[-2][0], "08_bw145_tile1_stretch400")
        self.assertEqual(variants[-1][0], "08_bw145_tile2_stretch400")
        self.assertEqual([v[2] for v in variants], [
            None, None, None, None, 480, 640, 640, 400, 400
        ])

    def test_input_original_is_bit_identical_to_existing_runner(self):
        img = Image.new("RGB", (400, 48), (50, 100, 150))
        expected_x, expected_w = prepare_ink(img, np, Image)
        actual_x, actual_w = prepare_variant(img, np, Image)
        self.assertTrue(np.array_equal(actual_x, expected_x))
        self.assertTrue(np.array_equal(actual_w, expected_w))

    def test_forced_width_produces_normalized_ink(self):
        img = Image.new("L", (400, 48), "white")
        img.putpixel((0, 0), 0)
        x, w = prepare_variant(img, np, Image, forced_width=640)
        self.assertEqual(x.shape, (1, 1, 32, 640))
        self.assertEqual(int(w[0]), 640)
        self.assertTrue((x >= 0).all() and (x <= 1).all())
        self.assertEqual(x.dtype, np.float32)

    def test_input_rejects_unsupported_width(self):
        img = Image.new("RGB", (300, 50), "white")
        for width in (31, 642, 2049, 500.0):
            with self.assertRaises(ValueError):
                prepare_variant(img, np, Image, forced_width=width)

    def test_original_image_not_modified_by_variants(self):
        img = Image.new("RGB", (1650, 178), (210, 210, 210))
        before = img.tobytes()
        list(make_variants(img))
        self.assertEqual(img.tobytes(), before)
        self.assertEqual(img.size, (1650, 178))

    def test_decodes_raw_ctc_without_filling_in_digits(self):
        alphabet = ["ا", "ب"]
        ids = np.asarray([[0, 1, 1, 0, 2]], dtype=np.int64)
        conf = np.asarray([[0.9, 0.9, 0.9, 0.9, 0.9]], dtype=np.float32)
        lengths = np.asarray([5], dtype=np.int64)
        text, score = recognition_from_outputs(ids, conf, lengths, alphabet, np)
        self.assertEqual(text, "با")
        self.assertAlmostEqual(score, 0.9, places=5)

    def test_bad_ctc_length_rejected(self):
        ids = np.zeros((1, 3), dtype=np.int64)
        conf = np.ones((1, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            recognition_from_outputs(ids, conf, np.asarray([4]), ["ا"], np)


if __name__ == "__main__":
    unittest.main()
