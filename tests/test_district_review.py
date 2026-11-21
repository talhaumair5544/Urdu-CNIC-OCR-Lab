"""No complete identity records, pure synthetic district fragments only."""
import unittest

from district_review import district_review_suggestions


class DistrictReviewTests(unittest.TestCase):
    def test_misread_visible_district_gets_review_candidate(self):
        hits = district_review_suggestions("ضلع بماولنگر")
        self.assertTrue(any(x["suggested_district"] == "بہاولنگر" for x in hits))
        self.assertTrue(all(x["original_ocr_unchanged"] for x in hits))

    def test_correct_district_not_modified(self):
        self.assertEqual(district_review_suggestions("ضلع بہاولنگر"), [])

    def test_without_visible_label_no_address_guess(self):
        self.assertEqual(district_review_suggestions("بماولنگر"), [])
        self.assertEqual(district_review_suggestions(""), [])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            district_review_suggestions("ضلع فرضی", 1.01)


if __name__ == "__main__":
    unittest.main()
