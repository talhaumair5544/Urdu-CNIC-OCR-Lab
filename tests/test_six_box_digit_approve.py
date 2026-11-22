"""Synthetic human approval gate tests. No real card images or identity info."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from six_box_digit_approve import (
    LABELS, build_verified_record, save_verified_local, validate_human_entry,
)


class DigitManualApprovalTests(unittest.TestCase):
    def test_two_separate_orig_image_fields(self):
        self.assertEqual(LABELS, (("current", 3), ("permanent", 6)))

    def test_matching_double_entry_requires_explicit_image_checkbox(self):
        self.assertEqual(validate_human_entry("999", "999", True), "999")
        with self.assertRaises(ValueError):
            validate_human_entry("999", "999", False)

    def test_bad_input_or_mismatch_rejected(self):
        for first, again in [
            ("999", "998"),
            ("999", ""),
            ("", ""),
            ("9a9", "9a9"),
            ("999 8", "999 8"),
            ("9999999", "9999999"),
            ("۹۹۹", "۹۹۹"),
        ]:
            with self.subTest(first=first):
                with self.assertRaises(ValueError):
                    validate_human_entry(first, again, True)

    def test_different_address_numbers_allowed(self):
        result = build_verified_record({
            "current": {"first": "999", "again": "999", "image_checked": True},
            "permanent": {"first": "998", "again": "998", "image_checked": True},
        })
        self.assertEqual(result["current_address"]["chak_number"], "999")
        self.assertEqual(result["permanent_address"]["chak_number"], "998")
        self.assertFalse(result["production_record_updated"])
        self.assertFalse(result["image_or_ocr_uploaded"])

    def test_missing_second_review_rejected(self):
        with self.assertRaises(ValueError):
            build_verified_record({
                "current": {"first": "999", "again": "999", "image_checked": True},
            })

    def test_rejected_field_does_not_approve_record(self):
        with self.assertRaises(ValueError):
            build_verified_record({
                "current": {"first": "999", "again": "999", "image_checked": True},
                "permanent": {"first": "998", "again": "998", "image_checked": False},
            })

    def test_record_contains_no_raw_ocr_or_person_id(self):
        record = build_verified_record({
            "current": {"first": "999", "again": "999", "image_checked": True},
            "permanent": {"first": "998", "again": "998", "image_checked": True},
        })
        self.assertNotIn("cnic", record)
        self.assertNotIn("person", record)
        self.assertNotIn("ocr_raw", record)
        self.assertNotIn("image_path", record)

    def test_local_json_only_after_explicit_complete_approval(self):
        record = build_verified_record({
            "current": {"first": "999", "again": "999", "image_checked": True},
            "permanent": {"first": "998", "again": "998", "image_checked": True},
        })
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertFalse((root / "manual_digit_reviews").exists())
            dest = save_verified_local(root, record)
            self.assertTrue(dest.is_file())
            stored = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(stored["current_address"]["chak_number"], "999")
            self.assertEqual(stored["permanent_address"]["chak_number"], "998")
            self.assertTrue(stored["current_address"]["human_verified_against_original_image"])
            self.assertFalse(stored["production_record_updated"])

    def test_rejected_and_non_numeric_approval_never_writes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            bad = {
                "current_address": {"chak_number": "999", "human_verified_against_original_image": True,
                                    "automatic_ocr_approval": False},
                "permanent_address": {"chak_number": "9A9", "human_verified_against_original_image": True,
                                      "automatic_ocr_approval": False},
            }
            with self.assertRaises(ValueError):
                save_verified_local(root, bad)
            self.assertFalse((root / "manual_digit_reviews").exists())

    def test_multiple_approved_reviews_do_not_overwrite(self):
        record = build_verified_record({
            "current": {"first": "999", "again": "999", "image_checked": True},
            "permanent": {"first": "999", "again": "999", "image_checked": True},
        })
        with TemporaryDirectory() as folder:
            first = save_verified_local(Path(folder), record)
            second = save_verified_local(Path(folder), record)
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_file())
            self.assertTrue(second.is_file())


if __name__ == "__main__":
    unittest.main()
