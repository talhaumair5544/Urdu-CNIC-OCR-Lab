"""No-private-data tests for 6-box GUI session to UTRNet/Geo mapping."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from PIL import Image
from multi_box_crop_gui import STEPS, step_filename
from six_box_geo_ocr import (
    HEADING_BOXES, OCR_BOXES, latest_complete_session,
    scan_plan, validate_session,
)


def fake_session(folder: Path, count: int = 6) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    boxes = []
    for index, (address, part) in enumerate(STEPS[:count], 1):
        filename = step_filename(address, part)
        Image.new("RGB", (200, 60), "white").save(folder / filename)
        boxes.append({
            "serial": index,
            "address_type": address,
            "part": part,
            "crop_filename": filename,
            "rect": [10, 20, 210, 80],
        })
    (folder / "boxes.json").write_text(
        json.dumps({
            "workflow": "three_current_then_three_permanent_manual_crops",
            "box_count": count,
            "required_box_count": 6,
            "crop_boxes": boxes,
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    return folder


class SixBoxGeoOcrTests(unittest.TestCase):
    def test_correct_six_role_mapping(self):
        self.assertEqual(HEADING_BOXES, (1, 4))
        self.assertEqual(
            [(n, a, p) for n, a, p, _ in OCR_BOXES],
            [
                (2, "current", 1),
                (3, "current", 2),
                (5, "permanent", 1),
                (6, "permanent", 2),
            ],
        )
        self.assertEqual(
            [str(p) for _, _, _, p in OCR_BOXES],
            ["current_1.png", "current_2.png",
             "permanent_1.png", "permanent_2.png"],
        )

    def test_complete_session_reads_all_six_and_scans_only_four(self):
        with TemporaryDirectory() as temp:
            folder = fake_session(Path(temp) / "session_20261121_000000_demo")
            paths = validate_session(folder)
            self.assertEqual(len(paths), 6)
            plan = scan_plan(paths)
            self.assertEqual(len(plan), 4)
            self.assertEqual([p["box_number"] for p in plan], [2, 3, 5, 6])
            self.assertEqual(
                [p["image_path"].name for p in plan],
                [
                    "02_current_2.png", "03_current_3.png",
                    "05_permanent_2.png", "06_permanent_3.png",
                ],
            )
            self.assertTrue(all(p["needs_manual_image_approval"] for p in plan))

    def test_incomplete_session_fails_closed(self):
        with TemporaryDirectory() as temp:
            partial = fake_session(Path(temp) / "session_partial", count=5)
            with self.assertRaises(ValueError):
                validate_session(partial)
            with self.assertRaises(FileNotFoundError):
                latest_complete_session(Path(temp))

    def test_missing_crop_fails_even_if_manifest_claims_six(self):
        with TemporaryDirectory() as temp:
            full = fake_session(Path(temp) / "session_all")
            (full / "06_permanent_3.png").unlink()
            with self.assertRaises(ValueError):
                validate_session(full)

    def test_mismatched_role_refused(self):
        with TemporaryDirectory() as temp:
            full = fake_session(Path(temp) / "session_all")
            path = full / "boxes.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["crop_boxes"][3]["address_type"] = "current"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "role/filename mismatch"):
                validate_session(full)

    def test_untrusted_manifest_path_ignored_rejected(self):
        with TemporaryDirectory() as temp:
            folder = fake_session(Path(temp) / "session_all")
            manifest = folder / "boxes.json"
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["crop_boxes"][0]["crop_filename"] = "../outside.png"
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "role/filename mismatch"):
                validate_session(folder)

    def test_latest_complete_session_ignores_latest_incomplete(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = fake_session(root / "session_older")
            second = fake_session(root / "session_newer", count=2)
            self.assertEqual(latest_complete_session(root), first)
            full_later = fake_session(root / "session_latest")
            self.assertEqual(latest_complete_session(root), full_later)

    def test_original_ocr_and_identity_never_needed_in_manifest(self):
        with TemporaryDirectory() as temp:
            folder = fake_session(Path(temp) / "session_test")
            info = json.loads((folder / "boxes.json").read_text(encoding="utf-8"))
            self.assertNotIn("cnic", info)
            self.assertNotIn("person", info)
            self.assertNotIn("ocr_text", info)
            self.assertEqual(info["required_box_count"], 6)

    def test_wrong_length_scan_plan_rejected(self):
        with self.assertRaises(ValueError):
            scan_plan([Path("x.png")] * 5)
        with self.assertRaises(ValueError):
            scan_plan([])


if __name__ == "__main__":
    unittest.main()
