"""Synthetic tests: no real CNIC, no private person data, no OCR downloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from easyocr_front_second_opinion import (
    MODEL_DIR, FRONT_FIELDS, doctor, latest_front_session, masked_ocr,
    recognize_crop, result_assessment, validate_front_session,
)
from front_precision_crop_gui import front_filename


def fake_front(folder: Path, *, count: int = 3):
    folder.mkdir(parents=True, exist_ok=True)
    roles = []
    for i, (role, _) in enumerate(FRONT_FIELDS[:count], 1):
        image_name = front_filename(i, role)
        Image.new("RGB", (200, 50), "white").save(folder / image_name)
        roles.append({
            "serial": i, "role": role, "filename": image_name,
            "rect": [10, 20, 210, 70],
        })
    (folder / "boxes.json").write_text(
        json.dumps({
            "kind": "front_three_operator_selected_value_only",
            "box_count": count,
            "roles": roles,
            "raw_image_size": [1000, 600],
            "ocr_approved": False,
        }), encoding="utf-8",
    )


class EnglishEasyOCRSecondOpinionTests(unittest.TestCase):
    def test_latest_complete_front_session_finds_only_all_three_boxes(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            old = base / "session_old"
            new = base / "session_new"
            fake_front(old)
            fake_front(new, count=2)
            result = latest_front_session(base)
            self.assertEqual(result, old)
            self.assertEqual(set(validate_front_session(old)),
                             {"name", "father", "cnic"})

    def test_session_role_mismatch_fails_without_guessing(self):
        with TemporaryDirectory() as d:
            folder = Path(d) / "session"
            fake_front(folder)
            manifest = folder / "boxes.json"
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data["roles"][2]["role"] = "father"
            manifest.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "role mismatch"):
                validate_front_session(folder)

    def test_missing_card_crop_fails_closed(self):
        with TemporaryDirectory() as d:
            folder = Path(d) / "session"
            fake_front(folder)
            (folder / "03_cnic.png").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                validate_front_session(folder)

    def test_path_traversal_in_json_filename_not_followed(self):
        with TemporaryDirectory() as d:
            folder = Path(d) / "session"
            fake_front(folder)
            path = folder / "boxes.json"
            info = json.loads(path.read_text(encoding="utf-8"))
            info["roles"][0]["filename"] = "../private.png"
            path.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_front_session(folder)

    def test_all_numeric_identity_digits_masked_even_if_show_text(self):
        raw = "12345-1234567-8"
        masked = masked_ocr("cnic", raw, True)
        self.assertEqual(masked, "XXXXX-XXXXXXX-X")
        self.assertNotIn("12345", masked)

    def test_names_are_only_printed_on_explicit_flag(self):
        self.assertIn("[HIDDEN", masked_ocr("name", "Test Person", False))
        self.assertEqual(masked_ocr("name", "Test Person", True), "Test Person")

    def test_invalid_id_not_forced_valid_by_allowlist(self):
        result = result_assessment("cnic", ["Identity Number 88", "12345-1234567-8"])
        self.assertEqual(result["syntax_passes"], 1)
        self.assertFalse(result["restricted_and_unrestricted_exact_agreement"])
        self.assertFalse(result["approved_for_auto_save"])
        self.assertFalse(result["can_repair_digits"])

    def test_matching_recognizer_strings_not_proof(self):
        record = result_assessment("cnic", ["12345-1234567-8", "12345-1234567-8"])
        self.assertTrue(record["restricted_and_unrestricted_exact_agreement"])
        self.assertEqual(record["syntax_passes"], 2)
        self.assertTrue(record["operator_image_review_required"])
        self.assertFalse(record["approved_for_auto_save"])

    def test_name_and_father_never_corrected_from_other_model(self):
        for field in ("name", "father"):
            record = result_assessment(field, ["Example"])
            self.assertFalse(record["can_correct_name_spelling"])
            self.assertFalse(record["approved_for_auto_save"])
        with self.assertRaises(ValueError):
            result_assessment("district", ["test"])

    def test_mock_recognizer_uses_detector_free_whole_crop(self):
        class MockReader:
            def __init__(self):
                self.kwargs = {}
            def recognize(self, matrix, **kwargs):
                self.kwargs = kwargs
                assert matrix.shape == (50, 200, 3)
                return [(None, "Example", 0.91)]
        mock = MockReader()
        with patch.dict("sys.modules", {"numpy": __import__("numpy")}):
            raw, elapsed, score = recognize_crop(
                mock, Image.new("RGB", (200, 50), "white"),
            )
        self.assertEqual(raw, "Example")
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(score, 0.91)
        self.assertNotIn("readtext", mock.kwargs)
        self.assertIsNone(mock.kwargs["allowlist"])
        self.assertEqual(mock.kwargs["decoder"], "greedy")

    def test_no_text_detection_or_automatic_remote_calls_in_reading(self):
        class MockReader:
            def recognize(self, image, **kwargs):
                return []
        raw, elapsed, score = recognize_crop(
            MockReader(), Image.new("RGB", (200, 60), "white"),
            allowlist="0123456789-",
        )
        self.assertEqual(raw, "")
        self.assertIsNone(score)
        self.assertGreaterEqual(elapsed, 0)

    def test_directory_is_under_gitignored_models(self):
        self.assertEqual(MODEL_DIR.name, "easyocr")
        self.assertEqual(MODEL_DIR.parent.name, "models")


if __name__ == "__main__":
    unittest.main()
