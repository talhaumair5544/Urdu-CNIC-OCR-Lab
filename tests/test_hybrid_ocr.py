"""No private CNIC data; inspect simulated OCR and regional suggestions."""
import unittest
from hybrid_ocr import match_in_observed_text, review_candidates


class HybridMatchingTests(unittest.TestCase):
    def test_no_address_does_not_generate_address(self):
        self.assertEqual(review_candidates("", "31102"), [])
        self.assertEqual(review_candidates("12345", "31102"), [])

    def test_ocr_similarity_needs_visible_span(self):
        score, span = match_in_observed_text("تحصیل چشتیاں ضلع بہاولنگر", "چشتیاں")
        self.assertGreaterEqual(score, 0.99)
        self.assertEqual(span, "چشتیاں")

    def test_matching_proposes_not_replaces(self):
        hits = review_candidates("ڈاک خانہ چشتین ضلع بہاولنگر", "31102")
        self.assertTrue(any(x["candidate"] == "بہاولنگر" for x in hits))
        self.assertTrue(all(x["requires_operator_review"] for x in hits))
        self.assertTrue(all(not x["changes_original_ocr"] for x in hits))

    def test_other_region_must_remain_searchable(self):
        hits = review_candidates("مستقل پتہ لاہور", "31102")
        self.assertTrue(any(x["candidate"] == "لاہور" for x in hits))
        self.assertTrue(all(x["visible_ocr_span"] for x in hits))


if __name__ == "__main__":
    unittest.main()
