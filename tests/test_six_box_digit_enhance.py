"""Synthetic/no-private-image tests of offline enhanced number OCR."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageOps
import numpy as np

from multi_box_crop_gui import STEPS, step_filename
from six_box_digit_enhance import (
    VARIANTS, image_tensor, infer_variant, latest_complete_digit_check,
    proposed_numeric_token, show_variant, summary, variants_for,
)


def fake_complete_session(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    crops = []
    for i, (area, part) in enumerate(STEPS, 1):
        filename = step_filename(area, part)
        Image.new("RGB", (180, 50), "white").save(folder / filename)
        crops.append({
            "serial": i, "address_type": area, "part": part,
            "rect": [10, 20, 190, 70], "crop_filename": filename,
        })
    (folder/"boxes.json").write_text(
        json.dumps({
            "workflow": "three_current_then_three_permanent_manual_crops",
            "box_count": 6, "required_box_count": 6, "crop_boxes": crops,
        }), encoding="utf-8",
    )


class EnhancedDigitsTests(unittest.TestCase):
    def test_pu174_is_tentative_not_valid_numeric_ocr(self):
        p = proposed_numeric_token("Pu174")
        self.assertEqual(p["possible_digits_private"], "174")
        self.assertEqual(p["raw_private"], "Pu174")
        self.assertFalse(p["numeric_shape_valid"])
        self.assertFalse(p["approved"])
        self.assertFalse(p["may_replace_raw"])
        self.assertEqual(p["status"], "NON_DIGIT_NOISE_NEEDS_IMAGE_REVIEW")

    def test_one_clean_candidate_is_still_not_approved(self):
        a = proposed_numeric_token("174")
        b = proposed_numeric_token("Pu174")
        result = summary([a, b])
        self.assertEqual(result["status"], "CLEAN_NUMERIC_VARIANT_EXISTS_NOT_VERIFIED")
        self.assertEqual(result["tentative_options_private"], ["174"])
        self.assertEqual(result["clean_variants"], 1)
        self.assertFalse(result["approved"])

    def test_disagreement_across_variants_is_never_voted_away(self):
        result = summary([
            proposed_numeric_token("174"),
            proposed_numeric_token("Pu114"),
            proposed_numeric_token("174"),
        ])
        self.assertEqual(result["status"], "OCR_VARIANTS_DISAGREE_MANUAL_REVIEW")
        self.assertEqual(result["tentative_options_private"], ["114", "174"])
        self.assertTrue(result["human_image_check_required"])

    def test_multiple_numeric_runs_and_empty_are_not_guessed(self):
        for raw in ("", "abc", "17-4", "174 123", "1xx74", "1234567"):
            p = proposed_numeric_token(raw)
            self.assertIsNone(p["possible_digits_private"])
            self.assertFalse(p["numeric_shape_valid"])

    def test_dont_print_private_digits_by_default(self):
        report = proposed_numeric_token("Pu174")
        out = []
        show_variant("permanent", "original", report, 11.0, False,
                     output=lambda *a: out.append(" ".join(map(str,a))))
        self.assertNotIn("174", "\n".join(out))
        self.assertNotIn("Pu", "\n".join(out))
        self.assertIn("NOISE", "\n".join(out))

    def test_explicit_private_print_only_for_local_request(self):
        out = []
        show_variant("permanent", "original", proposed_numeric_token("Pu174"),
                     11.0, True, output=lambda *a: out.append(" ".join(map(str,a))))
        self.assertIn("Pu174", "\n".join(out))
        self.assertIn("174", "\n".join(out))

    def test_three_image_variants_are_in_memory_same_dimensions(self):
        source = Image.new("RGB", (200, 45), "white")
        source.putpixel((18, 20), (15, 40, 64))
        all_versions = variants_for(source, ImageOps)
        self.assertEqual(tuple(all_versions), VARIANTS)
        self.assertEqual(len(all_versions), 3)
        self.assertTrue(all(im.size == (200, 45) for im in all_versions.values()))
        self.assertTrue(all(im.mode == "RGB" for im in all_versions.values()))

    def test_preprocess_matches_onnx_recognition_tensor_shape(self):
        image = Image.new("RGB", (200, 50), "white")
        tensor = image_tensor(image, [1, 3, 48, 320], 960, np, Image)
        self.assertEqual(tensor.shape, (1, 3, 48, 320))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(np.isfinite(tensor).all())

    def test_mock_onnx_inference(self):
        class Inp:
            name = "image"
            shape = [1, 3, 48, 320]
        class Mock:
            def get_inputs(self):
                return [Inp()]
            def run(self, args, inputs):
                assert inputs["image"].shape == (1, 3, 48, 320)
                out = np.zeros((1, 5, 3), dtype=np.float32)
                for index, cls in enumerate([1, 1, 0, 2, 2]):
                    out[0, index, cls] = 9
                return [out]
        raw, ms = infer_variant(Mock(), ["A", "B"],
                                Image.new("RGB", (200, 50), "white"),
                                960, np, Image)
        self.assertEqual(raw, "AB")
        self.assertGreaterEqual(ms, 0)

    def test_reuses_latest_complete_digit_pair_without_mixing(self):
        with TemporaryDirectory() as d:
            home = Path(d) / "session_demo"
            fake_complete_session(home)
            checks = home / "digit_checks"
            older = checks / "check_0000"
            older.mkdir(parents=True)
            Image.new("RGB", (45, 20), "white").save(older/"current.png")
            Image.new("RGB", (45, 20), "white").save(older/"permanent.png")
            newer = checks / "check_9999"
            newer.mkdir()
            Image.new("RGB", (45, 20), "white").save(newer/"current.png")
            Image.new("RGB", (45, 20), "white").save(newer/"permanent.png")
            result = latest_complete_digit_check(home)
            self.assertEqual(result["current"].parent, newer)
            self.assertEqual(result["permanent"].parent, newer)

    def test_rejects_incomplete_or_unverified_six_box_session(self):
        with TemporaryDirectory() as d:
            home = Path(d) / "session_demo"
            fake_complete_session(home)
            with self.assertRaises(FileNotFoundError):
                latest_complete_digit_check(home)
            (home / "boxes.json").unlink()
            with self.assertRaises(ValueError):
                latest_complete_digit_check(home)


if __name__ == "__main__":
    unittest.main()
