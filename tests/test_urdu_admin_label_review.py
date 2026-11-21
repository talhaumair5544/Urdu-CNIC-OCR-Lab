"""Label-review tests with short synthetic fragments only, no true CNIC data."""
import unittest

from urdu_admin_label_review import tehsil_label_suggestions, urdu_words


class UrduAdministrativeLabelReviewTests(unittest.TestCase):
    def test_two_distinct_tehsil_label_errors_are_suggested(self):
        for observed in ("مخصیل", "تخصیل"):
            hits = tehsil_label_suggestions(observed + " چشتیاں", "31102")
            self.assertEqual(len(hits), 1)
            result = hits[0]
            self.assertEqual(result["observed_label"], observed)
            self.assertEqual(result["suggested_label"], "تحصیل")
            self.assertEqual(result["observed_tehsil"], "چشتیاں")
            self.assertTrue(result["regional_hint_match"])
            self.assertTrue(result["requires_operator_review"])
            self.assertTrue(result["original_ocr_unchanged"])

    def test_correct_label_has_no_suggestion(self):
        self.assertEqual(tehsil_label_suggestions("تحصیل چشتیاں", "31102"), [])

    def test_prefix_without_ocr_evidence_does_not_invent_label(self):
        self.assertEqual(tehsil_label_suggestions("", "31102"), [])
        self.assertEqual(tehsil_label_suggestions("174", "31102"), [])
        self.assertEqual(tehsil_label_suggestions("مخصیل", "31102"), [])

    def test_unknown_place_prevents_unfounded_suggestion(self):
        self.assertEqual(tehsil_label_suggestions("مخصیل فرضی", "31102"), [])

    def test_visible_other_region_is_not_blocked(self):
        hits = tehsil_label_suggestions("تخصیل رائیونڈ", "31102")
        self.assertEqual(len(hits), 1)
        self.assertFalse(hits[0]["regional_hint_match"])

    def test_extracts_only_urdu_words(self):
        self.assertEqual(urdu_words("تحصیل چشتیاں، 174"), ["تحصیل", "چشتیاں"])


if __name__ == "__main__":
    unittest.main()
