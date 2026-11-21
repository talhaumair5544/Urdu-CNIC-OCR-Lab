"""Synthetic OCR text only; never record a complete real address or CNIC."""
import unittest

from post_office_review import best_visible_span, supplied_post_offices, suggested_post_offices


class PostOfficeReviewTests(unittest.TestCase):
    def test_reference_has_daharanwala(self):
        names = [x["name"] for x in supplied_post_offices("31102")]
        self.assertIn("ڈاہرانوالہ", names)

    def test_space_split_suggestion_is_review_only(self):
        # Only a place-name fragment, not a full or true home address.
        hits = suggested_post_offices("ڈاہر انوالہ", "31102")
        match = next(hit for hit in hits if hit["candidate"] == "ڈاہرانوالہ")
        self.assertEqual(match["observed_text"], "ڈاہر انوالہ")
        self.assertEqual(match["similarity_not_confidence"], 1.0)
        self.assertTrue(match["operator_review_required"])
        self.assertTrue(match["original_ocr_unchanged"])

    def test_absent_image_evidence_gives_no_candidates(self):
        self.assertEqual(suggested_post_offices("", "31102"), [])
        self.assertEqual(suggested_post_offices("چک", "31102"), [])

    def test_unknown_prefix_makes_no_address_claim(self):
        self.assertEqual(supplied_post_offices("99999"), [])

    def test_span_matching(self):
        score, visible = best_visible_span("ڈاہر انوالہ", "ڈاہرانوالہ")
        self.assertEqual(score, 1.0)
        self.assertEqual(visible, "ڈاہر انوالہ")


if __name__ == "__main__":
    unittest.main()
