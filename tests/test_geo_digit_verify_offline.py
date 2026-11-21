"""Pure, offline numeric comparison tests. No photos or neural checkpoints."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest

from geo_digit_verify_offline import (
    assess_pair, compare_groups, observed_numeric_tokens, print_result,
)


class OfflineDigitVerificationTests(unittest.TestCase):
    def test_never_invents_or_repairs_different_observations(self):
        result = assess_pair("چک نمبر 114 مراد", "مرا د 174 ربن")
        self.assertEqual(result["state"], "OCR_ENGINES_DISAGREE_MANUAL_IMAGE_REVIEW")
        self.assertEqual(result["small_tokens"], ["114"])
        self.assertEqual(result["easyocr_tokens"], ["174"])
        self.assertFalse(result["approved"])
        self.assertFalse(result["may_modify_raw_or_save"])
        self.assertTrue(result["requires_original_image_digit_inspection"])

    def test_models_can_agree_without_ground_truth(self):
        result = assess_pair("نمبر 174", "174 ربن")
        self.assertEqual(result["state"], "INDEPENDENT_ENGINES_AGREE_NOT_VERIFIED")
        self.assertFalse(result["approved"])

    def test_ambiguous_more_than_one_numeric_token_is_unresolved(self):
        self.assertEqual(
            assess_pair("نمبر 174 62230", "174")["state"],
            "UNRESOLVED_MISSING_OR_MULTIPLE_NUMBERS",
        )
        self.assertEqual(
            assess_pair("نمبر", "174")["state"],
            "UNRESOLVED_MISSING_OR_MULTIPLE_NUMBERS",
        )

    def test_urdu_and_arabic_digit_variants_are_same_token(self):
        self.assertEqual(observed_numeric_tokens("نمبر ۱۷۴"), ["174"])
        self.assertEqual(observed_numeric_tokens("نمبر ١٧٤"), ["174"])
        self.assertEqual(observed_numeric_tokens("نمبر 174مراد"), ["174"])

    def test_cross_engine_numeric_disagreement_is_not_address_proof(self):
        pairs = {
            "current": assess_pair("نمبر 174", "174 ربن"),
            "permanent": assess_pair("نمبر 114", "174 ربن"),
        }
        relationships = compare_groups(pairs)
        self.assertEqual(relationships["utrnet_small"], "DIFFERENT")
        self.assertEqual(relationships["easyocr"], "SAME_NOT_VERIFIED")

    def test_default_stdout_does_not_leak_private_digits(self):
        result = assess_pair("نمبر 114", "174")
        capture = StringIO()
        print_result("permanent", result, show_digits=False, output=lambda *args:
                     print(*args, file=capture))
        self.assertNotIn("114", capture.getvalue())
        self.assertNotIn("174", capture.getvalue())
        self.assertIn("NOT APPROVED", capture.getvalue())

    def test_explicit_local_print_contains_ocr_digits(self):
        result = assess_pair("نمبر 114", "174")
        capture = StringIO()
        print_result("permanent", result, show_digits=True, output=lambda *args:
                     print(*args, file=capture))
        self.assertIn("114", capture.getvalue())
        self.assertIn("174", capture.getvalue())


if __name__ == "__main__":
    unittest.main()
