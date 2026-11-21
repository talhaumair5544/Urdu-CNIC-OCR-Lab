"""Offline Phase 3 tests: synthetic place names, no real CNIC records."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from geo_cross_check import address_group, compare_named_addresses, print_review
from geo_local_names import add_confirmed, local_candidates, local_db_for, validate_single_place
from geo_match import suggestions
from geo_sqlite import build_database
from geo_utrnet_offline import build_line_reports


class GeoPhase3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "geo.sqlite3"
        build_database(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_crop_classification_only_known_names(self):
        self.assertEqual(address_group(Path("current_1.png")), "current")
        self.assertEqual(address_group(Path("permanent_2.png")), "permanent")
        self.assertIsNone(address_group(Path("random.png")))
        self.assertIsNone(address_group(Path("current_other_image.png")))

    def test_compare_current_permanent_number_disagreement_without_rewrite(self):
        paths = [Path("current_1.png"), Path("current_2.png"),
                 Path("permanent_1.png"), Path("permanent_2.png")]
        samples = [
            "ڈاک خانہ ڈاہرانوالہ",
            "چک نمبر 999 مراد، تحصیل چشتیاں، ضلع بہاولنگر",
            "ڈاک خانہ ڈاہرانوالہ",
            "چک نمبر 998 مراد، تحصیل چشتیاں، ضلع بہاولنگر",
        ]
        reports = build_line_reports(samples, self.db)
        check = compare_named_addresses(paths, reports, self.db)
        self.assertTrue(check["compared_distinct_address_types"])
        self.assertTrue(check["different_numeric_ocr_values"])
        self.assertTrue(check["warning_only_not_proof_of_ocr_error"])
        self.assertEqual(check["groups"]["current"]["observed_chak_numbers_private"], ["999"])
        self.assertEqual(check["groups"]["permanent"]["observed_chak_numbers_private"], ["998"])
        self.assertEqual(
            check["groups"]["current"]["district_tehsil_candidate_relationship"],
            "supported_by_user_supplied_reference_only",
        )
        self.assertEqual(
            check["groups"]["current"]["district_post_office_candidate_relationship"],
            "supported_by_user_supplied_reference_only",
        )
        out = StringIO()
        with redirect_stdout(out):
            print_review(check, show_text=False)
        plain = out.getvalue()
        self.assertNotIn("999", plain)
        self.assertNotIn("998", plain)
        self.assertIn("CAUTION", plain)
        self.assertIn("Verify EACH", plain)

    def test_same_numeric_value_still_not_automatically_approved(self):
        paths = [Path("current_2.png"), Path("permanent_2.png")]
        reports = build_line_reports(["چک نمبر 999 مراد", "چک نمبر 999 مراد"], self.db)
        result = compare_named_addresses(paths, reports, self.db)
        self.assertFalse(result["different_numeric_ocr_values"])
        self.assertTrue(result["never_copy_numeric_or_address_from_other_group"])

    def test_missing_group_not_equated_to_match(self):
        result = compare_named_addresses(
            [Path("other.png"), Path("current_2.png")],
            build_line_reports(["چک نمبر 999 مراد", "چک نمبر 999 مراد"], self.db),
            self.db,
        )
        self.assertIsNone(result["different_numeric_ocr_values"])

    def test_local_dictionary_not_written_before_explicit_approval(self):
        self.assertFalse(local_db_for(self.db).exists())
        with self.assertRaises(ValueError):
            add_confirmed("نمونہ بستی", main_db=self.db, operator_confirmed=False)
        self.assertFalse(local_db_for(self.db).exists())
        self.assertEqual(local_candidates("locality", self.db), [])

    def test_local_operator_approved_name_survives_public_gazetteer_rebuild(self):
        local_file = add_confirmed(
            "نمونہ بستی", district="بہاولنگر",
            main_db=self.db, operator_confirmed=True,
        )
        self.assertTrue(local_file.is_file())
        matches = suggestions("نمونہ بستی", "locality", district="بہاولنگر",
                              db=self.db, threshold=0.95)
        self.assertTrue(any(
            m["candidate"] == "نمونہ بستی"
            and m["reference_source"] == "local_device_operator_verified_not_official"
            and not m["data_officially_verified"] for m in matches
        ))
        self.assertFalse(any(m["candidate"] == "نمونہ بستی"
                             for m in suggestions(
                                 "نمونہ بستی", "locality",
                                 district="لاہور", db=self.db, threshold=0.95
                             )))
        build_database(self.db)
        self.assertTrue(local_file.exists())
        self.assertTrue(any(m["candidate"] == "نمونہ بستی" for m in
                            suggestions("نمونہ بستی", "locality", db=self.db)))

    def test_local_name_input_rejects_digits_and_full_address(self):
        for value in ("12345", "نمونہ 123", "نمونہ، ضلع کہیں", ""):
            with self.assertRaises(ValueError):
                validate_single_place(value, "Locality")


if __name__ == "__main__":
    unittest.main()
