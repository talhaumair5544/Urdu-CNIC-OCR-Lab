"""Geo SQLite + fuzzy + opt-in approval tests. No personal identity records."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from geo_match import compact, ratio, suggestions
from geo_review import choose_from_candidates, interactive_review
from geo_sqlite import build_database, get_stats


class GeoSQLiteOfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "pakistan_geo.sqlite3"
        cls.counts = build_database(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_five_complete_user_tables_imported(self):
        self.assertEqual(self.counts["source_files"], 5)
        self.assertEqual(self.counts["districts"], 164)
        self.assertEqual(self.counts["cnic_prefix3"], 136)
        self.assertEqual(self.counts["chak_suffixes"], 48)
        self.assertEqual(self.counts["localities"], 113)
        self.assertEqual(self.counts["post_office_groups"], 98)
        self.assertGreater(self.counts["tehsils"], 350)
        self.assertGreater(self.counts["post_offices"], 250)
        self.assertEqual(get_stats(self.db), self.counts)

    def test_database_preserves_uncertified_sources_and_exact_relations(self):
        with closing(sqlite3.connect(self.db)) as conn:
            source = conn.execute(
                "SELECT trust_level FROM source_files WHERE filename=?",
                ("district_tehsil.md",),
            ).fetchone()
            self.assertEqual(source, ("user_supplied_unverified",))
            self.assertTrue(conn.execute(
                "SELECT 1 FROM tehsils t JOIN districts d ON d.id=t.district_id "
                "WHERE d.name=? AND t.name=?",
                ("بہاولنگر", "چشتیاں"),
            ).fetchone())
            # Isolated 3 digit prefix may hint a registration district only.
            self.assertEqual(conn.execute(
                "SELECT district_label FROM cnic_prefix3 WHERE code='311'"
            ).fetchone(), ("بہاولنگر",))
            self.assertFalse(conn.execute(
                "SELECT 1 FROM tehsils WHERE name LIKE '%کوئی الگ تحصیل نہیں%'"
            ).fetchone())

    def test_fuzzy_district_spelling_is_a_suggestion_not_a_replacement(self):
        results = suggestions("بماولنگر", "district", db=self.db,
                              threshold=0.60)
        self.assertTrue(any(x["candidate"] == "بہاولنگر" for x in results))
        self.assertEqual(results[0]["ocr_original"], "بماولنگر")
        self.assertFalse(results[0]["data_officially_verified"])
        self.assertTrue(results[0]["operator_must_verify_original_image"])

    def test_tehsil_is_filtered_only_by_explicit_district(self):
        results = suggestions("چشتیاں", "tehsil", db=self.db,
                              district="بہاولنگر", threshold=0.8)
        self.assertTrue(any(x["candidate"] == "چشتیاں" for x in results))
        wrong = suggestions("چشتیاں", "tehsil", db=self.db,
                            district="لاہور", threshold=0.8)
        self.assertFalse(any(x["candidate"] == "چشتیاں" for x in wrong))

    def test_post_office_and_suffix_are_available(self):
        offices = suggestions("ڈاہرانوالہ", "post_office", db=self.db,
                              district="بہاولنگر", threshold=0.9)
        self.assertTrue(any(x["candidate"] == "ڈاہرانوالہ" for x in offices))
        suffixes = suggestions("مراد", "chak_suffix", db=self.db,
                               threshold=0.95)
        self.assertTrue(any(x["candidate"] == "مراد" for x in suffixes))

    def test_normalization_does_not_erase_original_or_invent_digits(self):
        self.assertEqual(compact("تحصیل چشتیاں"), compact("تحصیل  چشتیاں"))
        self.assertGreater(ratio("ڈامرانوالہ", "ڈاہرانوالہ"), 0.5)
        self.assertEqual(suggestions("114", "chak_suffix", db=self.db), [])
        self.assertEqual(suggestions("174", "district", db=self.db), [])

    def test_bad_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            suggestions("چشتیاں", "alien", db=self.db)
        with self.assertRaises(ValueError):
            suggestions("چشتیاں", "tehsil", db=self.db, threshold=2)
        with self.assertRaises(FileNotFoundError):
            suggestions("بہاولنگر", "district", db=Path(self.tmp.name)/"missing.sqlite3")

    def test_manual_review_default_does_not_write_a_file(self):
        responses = iter(["current", "بہاولنگر", "0", "YES", "", "", "", "", ""])
        got = interactive_review(
            db=self.db, save=False, input_func=lambda _="": next(responses),
            output_func=lambda *args: None,
            save_root=Path(self.tmp.name)/"approved",
        )
        self.assertEqual(got["fields"]["district"]["human_verified_value"], "بہاولنگر")
        self.assertFalse((Path(self.tmp.name)/"approved").exists())

    def test_rejection_never_saves(self):
        # Separate directory from the successful-save test. Alphabetically,
        # that test executes first; reuse previously caused a false failure.
        rejected_dir = Path(self.tmp.name) / "approved_rejected_only"
        self.assertFalse(rejected_dir.exists())
        responses = iter(["current", "بہاولنگر", "0", "NO"])
        with self.assertRaises(ValueError):
            interactive_review(
                db=self.db, save=True, input_func=lambda _="": next(responses),
                output_func=lambda *args: None,
                save_root=rejected_dir,
            )
        self.assertFalse(rejected_dir.exists())

    def test_only_per_field_verified_then_save_writes_ignored_private_file(self):
        out = Path(self.tmp.name)/"approved"
        responses = iter(["permanent", "بہاولنگر", "0", "YES", "", "", "", "", "", "SAVE"])
        got = interactive_review(
            db=self.db, save=True, input_func=lambda _="": next(responses),
            output_func=lambda *args: None,
            save_root=out,
        )
        files = list(out.glob("geo_review_*.json"))
        self.assertEqual(len(files), 1)
        saved = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(saved, got)
        self.assertTrue(saved["fields"]["district"]["human_verified_against_original_image"])
        self.assertTrue(saved["no_cnic_prefix_inferred_address"])


if __name__ == "__main__":
    unittest.main()
