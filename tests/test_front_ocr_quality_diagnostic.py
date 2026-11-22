"""Synthetic tests only for Windows offline FRONT OCR quality diagnostic."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageOps
import numpy as np

from front_ocr_quality_diagnostic import (
    DEFAULT_CROPS, FIELD_NAMES, VARIANTS, WIDTHS,
    field_summary, field_diagnostics, print_variant, run_sweep,
)


class FrontOCRDiagnosticTests(unittest.TestCase):
    def test_exactly_three_front_fields(self):
        self.assertEqual(FIELD_NAMES, ("name", "father", "cnic"))
        self.assertEqual(tuple(DEFAULT_CROPS.parts[-2:]), ("outputs", "front_crops"))

    def test_two_recognition_widths_and_three_memory_variants(self):
        self.assertEqual(WIDTHS, (960, 1280))
        self.assertEqual(VARIANTS, ("original", "gray_auto", "contrast_bw"))

    def test_bad_name_father_spelling_is_never_auto_approved(self):
        for field in ("name", "father"):
            report = field_summary(field, ["AnExample", "AnExampl", "An Example"])
            self.assertFalse(report["auto_approved"])
            self.assertFalse(report["safe_to_autofill"])
            self.assertEqual(report["distinct_outputs"], 3)
            self.assertIsNone(report["cnic_shape_pass_count"])

    def test_fully_incorrect_13_digit_shape_is_not_proof_of_identity(self):
        reports = field_summary("cnic", [
            "12345-1234567-8", "1234512345678", "12345-1234567-8"
        ])
        self.assertEqual(reports["cnic_shape_pass_count"], 3)
        self.assertFalse(reports["auto_approved"])
        self.assertTrue(reports["requires_original_image_review"])

    def test_misformatted_cnic_never_passes_syntax(self):
        result = field_summary(
            "cnic", ["123456-12345-1", "123451234567",
                     "12345-123456-1", "12345-1234567-1X"]
        )
        self.assertEqual(result["cnic_shape_pass_count"], 0)
        self.assertFalse(result["safe_to_autofill"])

    def test_print_variants_do_not_expose_sensitive_ocr_default(self):
        text = []
        print_variant(
            "name", 960, "original", "SyntheticName", 11.0,
            False, output=lambda *v: text.append(" ".join(map(str, v)))
        )
        self.assertNotIn("SyntheticName", "\n".join(text))
        self.assertIn("NOT_VERIFIED", "\n".join(text))

    def test_explicit_private_output_includes_raw_ocr(self):
        text = []
        print_variant(
            "name", 1280, "contrast_bw", "SyntheticName", 11.0,
            True, output=lambda *v: text.append(" ".join(map(str, v)))
        )
        self.assertIn("SyntheticName", "\n".join(text))
        self.assertIn("PRIVATE RAW OCR", "\n".join(text))

    def test_print_cnic_format_flag_without_full_number(self):
        text = []
        print_variant(
            "cnic", 960, "gray_auto", "12345-1234567-8", 9.0,
            False, output=lambda *v: text.append(" ".join(map(str, v)))
        )
        self.assertIn("format_13digits=True", "\n".join(text))
        self.assertNotIn("12345-1234567-8", "\n".join(text))

    def test_crop_geometry_warns_only_never_autocorrects(self):
        messages = []
        field_diagnostics(
            "cnic", Image.new("RGB", (900, 22)),
            output=lambda *v: messages.append(" ".join(map(str, v)))
        )
        self.assertIn("WARNING", "\n".join(messages))
        self.assertIn("very wide", "\n".join(messages))

    def test_unknown_field_and_empty_outputs_rejected(self):
        with self.assertRaises(ValueError):
            field_summary("unknown", ["x"])
        with self.assertRaises(ValueError):
            field_summary("name", [])

    def test_variants_do_not_require_new_image_files(self):
        from six_box_digit_enhance import variants_for
        image = Image.new("RGB", (340, 60), "white")
        images = variants_for(image, ImageOps)
        self.assertEqual(set(images), set(VARIANTS))
        self.assertEqual({im.size for im in images.values()}, {(340, 60)})


if __name__ == "__main__":
    unittest.main()
