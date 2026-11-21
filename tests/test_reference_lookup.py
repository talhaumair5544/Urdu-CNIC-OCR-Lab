"""Synthetic/unit tests only: no real CNIC or personal address data."""
import unittest
from reference_lookup import rows, normalize, prefix_hint, suggestions


class ReferenceLookupTests(unittest.TestCase):
    def test_supplied_table_sizes(self):
        self.assertEqual(len(rows("district_tehsil.md")), 164)
        self.assertEqual(len(rows("cnic_prefixes.md")), 136)
        self.assertEqual(len(rows("post_offices.md")), 98)
        self.assertEqual(len(rows("locality_names.md")), 113)
        self.assertEqual(len(rows("chak_suffixes.md")), 48)

    def test_registration_hint_not_address(self):
        hint = prefix_hint("311")
        self.assertIn("بہاولنگر", hint["historical_district_hint"]["district_label"])
        self.assertFalse(hint["is_current_or_permanent_address"])
        self.assertFalse(hint["may_reject_scanned_address"])

    def test_unknown_prefix_does_not_guess(self):
        hint = prefix_hint("999")
        self.assertIsNone(hint["registration_region_hint"])
        self.assertIsNone(hint["historical_district_hint"])

    def test_reject_complete_identity_number(self):
        with self.assertRaises(ValueError):
            prefix_hint("3110100000001")

    def test_matching_only_returns_review_suggestions(self):
        hits = suggestions("بہاولنکر", kind="district")
        self.assertTrue(any(hit["suggestion"] == "بہاولنگر" for hit in hits))
        self.assertTrue(all(hit["requires_operator_approval"] for hit in hits))
        self.assertTrue(all(hit["source_ocr_text"] == "بہاولنکر" for hit in hits))

    def test_normalization(self):
        self.assertEqual(normalize("كراچي"), normalize("کراچی"))


if __name__ == "__main__":
    unittest.main()
