"""Offline synthetic registration-zone lookup tests, no genuine identity data."""
import unittest
from prefix5_hints import hint_for_prefix5


class PrefixFiveTests(unittest.TestCase):
    def test_locality_lookup_is_unverified(self):
        result = hint_for_prefix5("31102")
        self.assertEqual(result["historical_district_hint"]["district_label"], "بہاولنگر")
        self.assertTrue(any(x["place_name"] == "چشتیاں" for x in result["supplied_locality_candidates"]))
        self.assertIn("ہارون آباد", result["tehsil_vocabulary_in_supplied_district"])
        self.assertFalse(result["is_home_address"])
        self.assertFalse(result["is_address_read_from_image"])
        self.assertTrue(result["must_not_overwrite_ocr_text"])

    def test_unknown_prefix_must_not_infer_address(self):
        result = hint_for_prefix5("99999")
        self.assertIsNone(result["historical_district_hint"])
        self.assertEqual(result["supplied_locality_candidates"], [])
        self.assertEqual(result["tehsil_vocabulary_in_supplied_district"], [])

    def test_full_cnic_rejected(self):
        with self.assertRaises(ValueError):
            hint_for_prefix5("3110200000000")


if __name__ == "__main__":
    unittest.main()
