"""Indra RTL OCR model-independent tests. No CNIC or remote calls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from indra_urdu_onnx import (
    decode_indra_ctc, load_rtl_characters, prepare_ink, LINE_HEIGHT,
)
from vendor_indra_rtl import flip


class IndraRTLContractTests(unittest.TestCase):
    def test_model_specific_ctc_vocab_is_read_from_meta(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"meta.json"
            path.write_text(json.dumps({"vocab_rtl": json.dumps({
                "blank": 0, "chars": ["ا", "ب", " ", "1", "7", "4"]
            })}), encoding="utf-8")
            self.assertEqual(
                load_rtl_characters(path), ["ا", "ب", " ", "1", "7", "4"]
            )
            path.write_text(json.dumps({"vocab_rtl": {"blank": 2, "chars": ["ا"]}}))
            with self.assertRaises(ValueError):
                load_rtl_characters(path)

    def test_ctc_collapses_duplicate_indices_preserves_blanks(self):
        self.assertEqual(decode_indra_ctc([0, 1, 1, 0, 2], ["ا", "ب"]),
                         flip("اب"))
        self.assertEqual(decode_indra_ctc([], ["ا", "ب"]), "")
        with self.assertRaises(ValueError):
            decode_indra_ctc([3], ["ا", "ب"])

    def test_bidirectional_flipper_keeps_numeric_run(self):
        source = "چک نمبر 174"
        visual = flip(source)
        self.assertIn("174", visual)
        self.assertEqual(flip(visual), source)

    def test_preprocess_black_text_on_white_paper(self):
        image = Image.new("L", (320, 32), 255)
        image.putpixel((0, 0), 0)
        pixels, widths = prepare_ink(image, np, Image)
        self.assertEqual(pixels.dtype, np.float32)
        self.assertEqual(pixels.shape, (1, 1, LINE_HEIGHT, 320))
        self.assertEqual(int(widths[0]), 320)
        self.assertAlmostEqual(float(pixels[0, 0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(pixels[0, 0, 0, 319]), 0.0)

    def test_preprocess_scaled_width_is_multiple_of_eight(self):
        image = Image.new("RGB", (1650, 178), "white")
        pixels, widths = prepare_ink(image, np, Image)
        self.assertTrue(pixels.shape[-1] % 8 == 0)
        self.assertEqual(int(widths[0]), round(1650 * 32 / 178))
        self.assertGreaterEqual(pixels.shape[-1], widths[0])

    def test_preprocess_threshold_is_optional_and_rejects_bad(self):
        img = Image.new("L", (40, 20), 150)
        raw, _ = prepare_ink(img, np, Image)
        bw, _ = prepare_ink(img, np, Image, threshold=170)
        self.assertGreater(float(bw.mean()), float(raw.mean()))
        with self.assertRaises(ValueError):
            prepare_ink(img, np, Image, threshold=255)


if __name__ == "__main__":
    unittest.main()
