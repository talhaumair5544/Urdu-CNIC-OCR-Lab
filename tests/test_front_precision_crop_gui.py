"""Synthetic unit tests only; no real CNIC photos, names or IDs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from front_precision_crop_gui import (
    FRONT_FIELDS, analyse_readings, front_filename, mask_number_groups,
    new_private_session,
)
from front_crop_gui import map_rect
from multi_box_crop_gui import create_numbered_overview


class FrontPrecisionTests(unittest.TestCase):
    def test_exact_three_fields_value_only(self):
        self.assertEqual([role for role, _ in FRONT_FIELDS],
                         ["name", "father", "cnic"])
        self.assertTrue(all("VALUE ONLY" in label for _, label in FRONT_FIELDS))
        self.assertIn("exclude Identity Number label", FRONT_FIELDS[2][1])

    def test_sequential_unique_numbered_file_names(self):
        self.assertEqual(
            [front_filename(i, role) for i, (role, _) in enumerate(FRONT_FIELDS, 1)],
            ["01_name.png", "02_father.png", "03_cnic.png"],
        )
        with self.assertRaises(ValueError):
            front_filename(2, "cnic")
        with self.assertRaises(ValueError):
            front_filename(4, "name")

    def test_complete_crop_coordinate_mapping_under_zoom(self):
        self.assertEqual(
            map_rect((200, 100), (460, 210), (1000, 800), (2000, 1600)),
            (400, 200, 920, 420),
        )

    def test_ocr_detects_identity_number_label_contamination(self):
        result = analyse_readings(
            "cnic", ["Identity Number66-4", "Iden102 N304066-4"]
        )
        self.assertTrue(result["possible_field_label_contamination"])
        self.assertTrue(result["has_nondigit_characters"])
        self.assertEqual(result["syntax_passes"], 0)
        self.assertFalse(result["automatic_approval"])
        self.assertFalse(result["production_safe_to_autofill"])

    def test_clean_synthetic_id_is_still_unverified(self):
        result = analyse_readings(
            "cnic", ["01234-1234567-8", "01234-1234567-8"]
        )
        self.assertFalse(result["possible_field_label_contamination"])
        self.assertEqual(result["syntax_passes"], 2)
        self.assertTrue(result["readings_agree"])
        self.assertTrue(result["requires_original_image_verification"])
        self.assertFalse(result["automatic_approval"])

    def test_different_names_must_not_be_autocorrected(self):
        result = analyse_readings("name", ["Example One", "Exampl One"])
        self.assertFalse(result["readings_agree"])
        self.assertFalse(result["production_safe_to_autofill"])
        self.assertNotIn("corrected_name", result)

    def test_invalid_field_or_empty_readings_rejected(self):
        with self.assertRaises(ValueError):
            analyse_readings("location", ["abc"])
        with self.assertRaises(ValueError):
            analyse_readings("name", [])

    def test_mask_numeric_strings_even_when_raw_text_shown(self):
        masked = mask_number_groups("Identity Number 01234-1234567-8")
        self.assertNotIn("01234-1234567-8", masked)
        self.assertIn("XXXXX-XXXXXXX-X", masked)
        self.assertIn("Identity Number", masked)

    def test_separate_sessions_never_overwrite_original_crops(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            first = new_private_session(root)
            second = new_private_session(root)
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_numbered_overview_with_synthetic_crops(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"overview_numbered.png"
            synthetic = Image.new("RGB", (600, 400), "white")
            boxes = [
                {"serial": idx, "rect": [10+100*idx, 50+80*idx,
                                         90+100*idx, 90+80*idx]}
                for idx in (1, 2, 3)
            ]
            create_numbered_overview(synthetic, boxes, path)
            self.assertTrue(path.is_file())
            with Image.open(path) as photo:
                self.assertEqual(photo.size, synthetic.size)


if __name__ == "__main__":
    unittest.main()
