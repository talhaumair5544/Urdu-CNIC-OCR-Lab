"""Phase 2 synthetic OCR-to-SQLite integration, no CNIC, images, or model weights."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from geo_sqlite import build_database
from geo_utrnet_offline import (
    build_line_reports, need_large_confirmation, render_geo_review, safe_summary,
)


class GeoUTRNetPhase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "geo.sqlite3"
        build_database(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_parses_utrnet_like_misspelled_district_without_modifying_ocr(self):
        sample = "چک نمبر 999 مراد، تخصیل چشتیاں، ضلع بماولنگر"
        report = build_line_reports([sample], self.db)[0]
        self.assertEqual(report["original_ocr_unchanged"], sample)
        self.assertTrue(report["no_automatic_changes"])
        self.assertTrue(report["requires_human_image_verification"])
        districts = [r for r in report["detected_observations"] if r["field"] == "district"]
        self.assertEqual(len(districts), 1)
        self.assertTrue(any(x["candidate"] == "بہاولنگر"
                            for x in districts[0]["review_candidates"]))

    def test_private_redaction_by_default(self):
        raw = "چک نمبر 999 مراد، ضلع بماولنگر"
        report = build_line_reports([raw], self.db)[0]
        printed = StringIO()
        with redirect_stdout(printed):
            render_geo_review(report, show_text=False)
        result = printed.getvalue()
        self.assertNotIn("999", result)
        self.assertNotIn("بماولنگر", result)
        self.assertNotIn("بہاولنگر", result)
        self.assertNotIn("مراد", result)
        self.assertIn("requires image review", result)
        self.assertEqual(safe_summary(report)[0]["field_type"], "chak_number")

    def test_optional_show_text_only_when_explicit(self):
        report = build_line_reports(["ضلع بماولنگر"], self.db)[0]
        printed = StringIO()
        with redirect_stdout(printed):
            render_geo_review(report, show_text=True)
        self.assertIn("بماولنگر", printed.getvalue())
        self.assertIn("بہاولنگر", printed.getvalue())

    def test_unknown_and_empty_text_stay_unresolved(self):
        reports = build_line_reports(["", "xyz"], self.db)
        self.assertFalse(reports[0]["detected_observations"])
        self.assertFalse(reports[1]["detected_observations"])
        self.assertTrue(reports[0]["requires_human_image_verification"])
        self.assertTrue(need_large_confirmation("", reports[0]))

    def test_digit_does_not_get_invented_from_reference(self):
        report = build_line_reports(["چک نمبر 114 مراد"], self.db)[0]
        nums = [v for v in report["detected_observations"] if v["field"] == "chak_number"]
        self.assertEqual(nums[0]["observed_ocr"], "114")
        self.assertEqual(nums[0]["review_candidates"], [])
        self.assertTrue(need_large_confirmation("چک نمبر 114 مراد", report))
        self.assertNotIn("174", str(report))


if __name__ == "__main__":
    unittest.main()
