"""PaddleOCR v5 decoding and geometry tests; no private documents or ONNX."""
import unittest
from pathlib import Path
from ppocrv5_urdu_onnx import (
    MIN_WIDTH, HEIGHT, DEFAULT_DICT,
    choose_width, decode_ctc, load_dictionary, paddle_reverse,
)


class PPocrV5Tests(unittest.TestCase):
    def test_official_dictionary_has_urdu_characters(self):
        dictionary = load_dictionary(DEFAULT_DICT)
        self.assertEqual(len(dictionary), 747)
        self.assertIn("چ", dictionary)
        self.assertIn("ے", dictionary)

    def test_paddle_right_to_left_reversal(self):
        self.assertEqual(paddle_reverse("کچ"), "چک")
        self.assertEqual(paddle_reverse("174کچ"), "چک174")
        self.assertEqual(paddle_reverse("174"), "174")

    def test_ctc_blank_duplicate(self):
        raw = ["ک", "چ"]
        self.assertEqual(decode_ctc([0, 1, 1, 0, 2], raw, 3, rtl=True), "چک")
        self.assertEqual(decode_ctc([0, 1, 1, 0, 2], raw, 3, rtl=False), "کچ")

    def test_wrong_dictionary_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_ctc([1], ["ا", "ب"], 99)

    def test_optional_space_class(self):
        self.assertEqual(decode_ctc([3], ["ا", "ب"], 4, rtl=True), " ")

    def test_auto_width_preserves_aspect_ratio(self):
        self.assertEqual(choose_width((1600, 180)), 448)
        self.assertEqual(choose_width((320, 48)), MIN_WIDTH)
        self.assertEqual(choose_width((2000, 40), 640), 640)
        self.assertEqual(choose_width((1600, 180), model_fixed_width=320), 320)
        self.assertEqual(HEIGHT, 48)

    def test_invalid_width_or_crop(self):
        with self.assertRaises(ValueError):
            choose_width((40, 40), 300)
        with self.assertRaises(ValueError):
            choose_width((1, 1))


if __name__ == "__main__":
    unittest.main()
