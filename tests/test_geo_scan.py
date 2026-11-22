"""Local OCR text -> geodata candidate scan: synthetic names and digits only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from geo_sqlite import build_database
from geo_scan import scan_ocr_text


class GeoTextScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "geo.sqlite3"
        build_database(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_spelling_candidates_without_digit_hallucination(self):
        source = "چک نمبر 999 مراد، تخصیل چشتیاں، ضلع بماولنگر"
        report = scan_ocr_text(source, db=self.db)
        self.assertEqual(report["original_ocr_unchanged"], source)
        self.assertTrue(report["no_automatic_changes"])
        observations = report["detected_observations"]
        self.assertTrue(any(x["field"] == "chak_number" and
                            x["observed_ocr"] == "999" and
                            not x["review_candidates"] for x in observations))
        self.assertTrue(any(x["field"] == "district" and any(
            y["candidate"] == "بہاولنگر" for y in x["review_candidates"]
        ) for x in observations))
        self.assertTrue(any(x["field"] == "tehsil" and any(
            y["candidate"] == "چشتیاں" for y in x["review_candidates"]
        ) for x in observations))
        self.assertTrue(any(x["field"] == "chak_suffix" and any(
            y["candidate"] == "مراد" for y in x["review_candidates"]
        ) for x in observations))

    def test_post_office_candidate(self):
        report = scan_ocr_text("ڈاک خانہ ڈاہرانوالہ", db=self.db)
        self.assertTrue(any(
            x["field"] == "post_office" and
            any(y["candidate"] == "ڈاہرانوالہ" for y in x["review_candidates"])
            for x in report["detected_observations"]
        ))

    def test_misrecognized_locality_label_is_extracted_without_inventing_place(self):
        for prefix in ("بستی", "بسستی", "ببستی"):
            raw = prefix + " نمونہ کالونی، ڈاک خانہ نامعلوم"
            report = scan_ocr_text(raw, db=self.db)
            observations = [entry for entry in report["detected_observations"]
                            if entry["field"] == "locality"]
            self.assertEqual(len(observations), 1)
            self.assertEqual(observations[0]["observed_ocr"], "نمونہ کالونی")
            self.assertEqual(report["original_ocr_unchanged"], raw)
            self.assertTrue(observations[0]["requires_image_verification"])

    def test_bad_input_and_numerals(self):
        with self.assertRaises(ValueError):
            scan_ocr_text("", db=self.db)
        with self.assertRaises(ValueError):
            scan_ocr_text("abc", db=self.db, limit=0)
        report = scan_ocr_text("چک نمبر ۱۱۴ مراد", db=self.db)
        self.assertTrue(any(
            x["field"] == "chak_number" and x["observed_ocr"] == "114"
            for x in report["detected_observations"]
        ))


if __name__ == "__main__":
    unittest.main()
