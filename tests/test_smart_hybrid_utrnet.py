"""Offline hybrid decisions without real identity records or model weights."""
import unittest

from smart_hybrid_utrnet import (
    visible_numbers, district_is_unrecognized,
    triage_line, check_disagreements,
)


class SmartHybridReviewTests(unittest.TestCase):
    def test_detects_ascii_and_urdu_digits(self):
        self.assertEqual(visible_numbers("نمبر ۱۲۳"), ["123"])
        self.assertEqual(visible_numbers("نمبر ١٤٧"), ["147"])

    def test_number_field_requires_large_even_if_valid_shape(self):
        info = triage_line("نمبر 124، تحصیل چشتیاں", "31102")
        self.assertTrue(info["needs_large"])
        self.assertIn("visible_numeric_field_needs_independent_verification",
                      info["issues"])

    def test_wrong_district_spelling_is_flagged_without_rewrite(self):
        self.assertTrue(district_is_unrecognized("ضلع بماولنگر"))
        info = triage_line("ضلع بماولنگر", "31102")
        self.assertTrue(info["needs_large"])
        self.assertIn("observed_district_not_in_supplied_reference", info["issues"])

    def test_correct_reference_district_has_no_forced_fallback(self):
        self.assertFalse(district_is_unrecognized("ضلع بہاولنگر"))
        self.assertFalse(triage_line("تحصیل چشتیاں، ضلع بہاولنگر", "31102")["needs_large"])

    def test_misread_label_requires_large_review(self):
        info = triage_line("تخصیل چشتیاں", "31102")
        self.assertTrue(info["needs_large"])
        self.assertIn("possible_admin_label_error", info["issues"])

    def test_no_prefix_invents_no_address(self):
        self.assertFalse(triage_line("ڈاک خانہ", "31102")["needs_large"])
        self.assertTrue(triage_line("", "31102")["needs_large"])

    def test_large_disagreement_cannot_override_small(self):
        comparison = check_disagreements("نمبر 124", "نمبر 174")
        self.assertTrue(comparison["number_disagreement"])
        self.assertEqual(comparison["small_numbers"], ["124"])
        self.assertEqual(comparison["large_numbers"], ["174"])
        self.assertTrue(comparison["human_review_required"])
        self.assertFalse(comparison["text_auto_corrected"])

    def test_agreement_not_a_claim_of_ground_truth(self):
        c = check_disagreements("تحصیل چشتیاں", "تحصیل چشتیاں")
        self.assertTrue(c["same_full_text"])
        self.assertTrue(c["human_review_required"])


if __name__ == "__main__":
    unittest.main()
