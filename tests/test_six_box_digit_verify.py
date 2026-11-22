"""Synthetic safety tests for 2-step Paddle numeric ROI from six saved boxes.

No source card photographs or personal numbers; only synthetic integers.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from back_digit_compare_onnx import classify_result, relationship
from multi_box_crop_gui import STEPS, step_filename
from six_box_digit_verify import NUMBER_BOXES, number_source_paths, unique_check_dir
from six_box_geo_ocr import latest_complete_session


def fake_six(folder: Path, count: int = 6):
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for index, (area, part) in enumerate(STEPS[:count], 1):
        name = step_filename(area, part)
        Image.new("RGB", (190, 48), "white").save(folder / name)
        records.append({
            "serial": index, "address_type": area, "part": part,
            "rect": [10, 20, 200, 68], "crop_filename": name,
        })
    (folder / "boxes.json").write_text(
        json.dumps({
            "workflow": "three_current_then_three_permanent_manual_crops",
            "box_count": count, "required_box_count": 6,
            "crop_boxes": records, "no_ocr_or_digit_auto_correction": True,
        }), encoding="utf-8",
    )


class SixBoxDigitVerifyTests(unittest.TestCase):
    def test_only_saved_box_three_and_six_are_sources(self):
        self.assertEqual(NUMBER_BOXES, (("current", 3), ("permanent", 6)))
        with TemporaryDirectory() as d:
            folder = Path(d) / "session_private"
            fake_six(folder)
            found = number_source_paths(folder)
            self.assertEqual(set(found), {"current", "permanent"})
            self.assertEqual(found["current"].name, "03_current_3.png")
            self.assertEqual(found["permanent"].name, "06_permanent_3.png")

    def test_incomplete_gui_session_rejected(self):
        with TemporaryDirectory() as d:
            folder = Path(d) / "session_partial"
            fake_six(folder, count=5)
            with self.assertRaises(ValueError):
                number_source_paths(folder)

    def test_separate_local_check_run_dir_no_stale_overwrite(self):
        with TemporaryDirectory() as d:
            home = Path(d)
            first = unique_check_dir(home)
            second = unique_check_dir(home)
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, home / "digit_checks")
            self.assertFalse(first.exists())

    def test_name_role_manifest_rejects_foreign_crop(self):
        with TemporaryDirectory() as d:
            home = Path(d)
            fake_six(home)
            path = home / "boxes.json"
            metadata = json.loads(path.read_text(encoding="utf-8"))
            metadata["crop_boxes"][2]["crop_filename"] = "../private-file.png"
            path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                number_source_paths(home)

    def test_numeric_disagreement_does_not_approve_anything(self):
        current = classify_result("999")
        permanent = classify_result("998")
        self.assertEqual(
            relationship(current, permanent),
            "DIFFERENT_OCR_NOT_PROOF_OF_ERROR",
        )
        self.assertFalse(current["approved_for_save"])
        self.assertFalse(permanent["approved_for_save"])

    def test_even_agreement_requires_visual_review(self):
        a = classify_result("999")
        b = classify_result("999")
        self.assertEqual(
            relationship(a, b), "SAME_OCR_NOT_PROOF_OF_SAME_ADDRESS",
        )
        self.assertTrue(a["human_image_review_required"])

    def test_recognizer_rejects_non_digit_result(self):
        self.assertFalse(classify_result("99O")["numeric_shape_ok"])
        self.assertFalse(classify_result("د 999")["numeric_shape_ok"])
        self.assertTrue(classify_result("999")["numeric_shape_ok"])


if __name__ == "__main__":
    unittest.main()
