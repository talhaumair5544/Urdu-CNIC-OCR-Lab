"""Synthetic front-side OCR tests: never use any real CNIC or private image."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from front_ppocrv5_english_onnx import (
    alphabet_for_classes, decode_ctc, input_width, parse_cnic,
    preprocess, read_characters, run_recognizer,
)
from front_crop_gui import map_rect


class EnglishFrontOCRTests(unittest.TestCase):
    def test_ctc_decodes_repeated_and_blank_characters(self):
        self.assertEqual(decode_ctc([1, 1, 0, 1, 2, 2, 0], ["A", "B"], 3), "AAB")

    def test_ctc_cannot_guess_unexpected_model_vocabulary(self):
        with self.assertRaises(ValueError):
            alphabet_for_classes(["A", "B"], 8)
        self.assertEqual(alphabet_for_classes(["A", "B"], 4), ["A", "B", " "])

    def test_fake_13_digit_format_is_only_syntax_not_identity_proof(self):
        valid = parse_cnic("01234-0000000-0")
        self.assertTrue(valid["format_5_7_1_or_13_digits"])
        self.assertTrue(valid["human_original_image_verification_required"])
        self.assertFalse(valid["verified_person_identity"])
        self.assertTrue(parse_cnic("0123400000000")["format_5_7_1_or_13_digits"])
        for bad in ("01234-000000-0", "prefix0123400000000", "01234 0000000 0", ""):
            self.assertFalse(parse_cnic(bad)["format_5_7_1_or_13_digits"])

    def test_crop_coordinates_map_to_unscaled_original(self):
        got = map_rect((100, 60), (300, 160), (600, 400), (1200, 800))
        self.assertEqual(got, (200, 120, 600, 320))
        with self.assertRaises(ValueError):
            map_rect((2, 3), (5, 4), (600, 400), (1200, 800))

    def test_aspect_width_clamps_without_distortion(self):
        self.assertEqual(input_width(1000, 50, 960), 960)
        self.assertEqual(input_width(240, 48, 960), 320)
        self.assertEqual(input_width(320, 48, 960, 320), 320)
        with self.assertRaises(ValueError):
            input_width(500, 50, 119)

    def test_author_yml_dictionary_contract_and_preprocess(self):
        from PIL import Image
        import numpy as np
        with TemporaryDirectory() as directory:
            home = Path(directory)
            yml = home / "inference.yml"
            chars = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
            yml.write_text(
                "PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n" +
                "".join("    - '" + c + "'\n" for c in chars),
                encoding="utf-8",
            )
            alphabet = read_characters(yml)
            self.assertEqual(alphabet, chars)
            png = home / "demo_synthetic.png"
            Image.new("RGB", (200, 40), "white").save(png)
            data = preprocess(png, 320, np, Image)
            self.assertEqual(data.shape, (1, 3, 48, 320))
            self.assertTrue(np.all(data[0, :, :, -1] == 0))
            self.assertTrue(np.isfinite(data).all())

    def test_mock_onnx_recognizer_ctc_and_input_tensor(self):
        from PIL import Image
        import numpy as np
        class FakeInput:
            name = "image"
            shape = [1, 3, 48, 320]
        class FakeSession:
            def get_inputs(self):
                return [FakeInput()]
            def run(self, requested, supplied):
                assert supplied["image"].shape == (1, 3, 48, 320)
                out = np.zeros((1, 5, 3), dtype=np.float32)
                for i, k in enumerate((1, 1, 0, 2, 2)):
                    out[0, i, k] = 2.0
                return [out]
        with TemporaryDirectory() as directory:
            png = Path(directory)/"synthetic.png"
            Image.new("RGB", (300, 60), "white").save(png)
            text, ms = run_recognizer(
                FakeSession(), ["A", "B"], png, 960, np, Image,
            )
            self.assertEqual(text, "AB")
            self.assertGreaterEqual(ms, 0)


if __name__ == "__main__":
    unittest.main()
