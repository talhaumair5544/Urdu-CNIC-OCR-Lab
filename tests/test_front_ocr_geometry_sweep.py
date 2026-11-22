"""Purely synthetic tests for actual-width offline front OCR geometry diagnostics."""
import unittest

from PIL import Image
from front_ocr_geometry_sweep import (
    DEFAULT_MAX_WIDTH, STRETCH_FACTORS, effective_geometry,
    horizontal_expand, print_reading,
)
from front_ppocrv5_english_onnx import input_width


class FrontGeometrySweepTests(unittest.TestCase):
    def test_max_width_960_1280_produce_same_320_for_saved_cnic_shape(self):
        self.assertEqual(input_width(297, 92, 960), 320)
        self.assertEqual(input_width(297, 92, 1280), 320)
        first = effective_geometry(297, 92, 1, [1, 3, 48, "width"], 960)
        second = effective_geometry(297, 92, 1, [1, 3, 48, "width"], 1280)
        self.assertEqual(first, second)
        self.assertEqual(first["content_pixels"], 155)
        self.assertEqual(first["right_padding_pixels"], 165)

    def test_three_factors_create_genuinely_distinct_content_widths(self):
        observed = [
            effective_geometry(297, 92, x, [1, 3, 48, "width"], 960)
            for x in STRETCH_FACTORS
        ]
        self.assertEqual([g["tensor_width"] for g in observed], [320, 320, 480])
        self.assertEqual([g["content_pixels"] for g in observed], [155, 310, 465])
        self.assertEqual([g["right_padding_pixels"] for g in observed], [165, 10, 15])
        self.assertTrue(all(not g["content_width_capped"] for g in observed))

    def test_name_geometry_also_exposes_previously_unused_right_padding(self):
        initial = effective_geometry(238, 96, 1, [1, 3, 48, "width"])
        self.assertEqual(initial["tensor_width"], 320)
        self.assertEqual(initial["content_pixels"], 119)
        self.assertEqual(initial["right_padding_pixels"], 201)
        enlarged = effective_geometry(238, 96, 3, [1, 3, 48, "width"])
        self.assertEqual(enlarged["tensor_width"], 384)
        self.assertEqual(enlarged["content_pixels"], 357)

    def test_fixed_width_input_detected_and_cap_reported(self):
        result = effective_geometry(297, 92, 3, [1, 3, 48, 320], 960)
        self.assertEqual(result["tensor_width"], 320)
        self.assertTrue(result["fixed_width_model"])
        self.assertTrue(result["content_width_capped"])
        self.assertEqual(result["right_padding_pixels"], 0)

    def test_multiplier_changes_width_not_height(self):
        original = Image.new("RGB", (297, 92), "white")
        self.assertEqual(horizontal_expand(original, 1, Image).size, (297, 92))
        self.assertEqual(horizontal_expand(original, 2, Image).size, (594, 92))
        self.assertEqual(horizontal_expand(original, 3, Image).size, (891, 92))
        self.assertEqual(original.size, (297, 92))

    def test_bad_multiplier_rejected(self):
        with self.assertRaises(ValueError):
            horizontal_expand(Image.new("RGB", (200, 50)), 4, Image)
        with self.assertRaises(ValueError):
            effective_geometry(297, 92, 4, [1, 3, 48, "width"])

    def test_bad_model_shape_rejected(self):
        for shape in ([1, 1, 48, "width"], [1, 3, 32, "width"], [1, 3, 48]):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    effective_geometry(300, 60, 1, shape)

    def test_tiny_source_fails_before_inference(self):
        with self.assertRaises(ValueError):
            effective_geometry(3, 60, 1, [1, 3, 48, "width"])

    def test_print_name_does_not_leak_private_raw_by_default(self):
        geom = effective_geometry(238, 96, 2, [1, 3, 48, "width"])
        messages = []
        print_reading("name", "original", 2, geom, "SyntheticPrivate", 9.1,
                      False, output=lambda *args: messages.append(" ".join(map(str,args))))
        s = "\n".join(messages)
        self.assertNotIn("SyntheticPrivate", s)
        self.assertIn("NOT_VERIFIED", s)
        self.assertIn("content=", s)

    def test_cnic_only_format_pass_is_not_identity_approval(self):
        geom = effective_geometry(297, 92, 3, [1, 3, 48, "width"])
        lines = []
        print_reading("cnic", "gray_auto", 3, geom, "01234-1234567-8", 10.1,
                      False, output=lambda *args: lines.append(" ".join(map(str,args))))
        s = "\n".join(lines)
        self.assertIn("ID-format=True", s)
        self.assertIn("NOT_VERIFIED", s)
        self.assertNotIn("01234-1234567-8", s)

    def test_print_private_raw_only_with_explicit_flag(self):
        geom = effective_geometry(238, 96, 2, [1, 3, 48, "width"])
        lines = []
        print_reading("name", "contrast_bw", 2, geom, "Example", 10.0,
                      True, output=lambda *args: lines.append(" ".join(map(str,args))))
        self.assertIn("PRIVATE RAW OCR: Example", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
