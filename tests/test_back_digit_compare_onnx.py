"""Windows back-side number comparison contract, synthetic digits only."""
import unittest

from back_digit_crop_gui import FIELDS, OUTPUT
from back_digit_compare_onnx import classify_result, printable_result, relationship


class WindowsBackDigitTests(unittest.TestCase):
    def test_number_validation_is_format_only(self):
        good = classify_result("174")
        self.assertTrue(good["numeric_shape_ok"])
        self.assertTrue(good["human_image_review_required"])
        self.assertFalse(good["approved_for_save"])
        for raw in ("", "174مراد", "174 123", "abc", "1234567", "۱۷۴"):
            self.assertFalse(classify_result(raw)["numeric_shape_ok"])

    def test_mismatched_addresses_do_not_autocorrect(self):
        a = classify_result("174")
        b = classify_result("104")
        self.assertEqual(
            relationship(a, b), "DIFFERENT_OCR_NOT_PROOF_OF_ERROR"
        )
        self.assertFalse(b["approved_for_save"])

    def test_equal_digits_are_not_ground_truth(self):
        a = classify_result("174")
        b = classify_result("174")
        self.assertEqual(
            relationship(a, b), "SAME_OCR_NOT_PROOF_OF_SAME_ADDRESS"
        )
        self.assertTrue(a["human_image_review_required"])

    def test_missing_ambiguous_or_non_numeric_field(self):
        self.assertEqual(
            relationship(classify_result("174"), classify_result("17O")),
            "INCOMPLETE_OR_AMBIGUOUS_OCR_MANUAL_REVIEW",
        )

    def test_no_digits_printed_without_flag(self):
        printed = []
        printable_result(
            "current", classify_result("174"), False,
            output=lambda *args: printed.append(" ".join(map(str, args))),
        )
        self.assertNotIn("174", "\n".join(printed))
        self.assertIn("UNVERIFIED", "\n".join(printed))

    def test_private_digits_print_only_when_requested(self):
        printed = []
        printable_result(
            "permanent", classify_result("104"), True,
            output=lambda *args: printed.append(" ".join(map(str, args))),
        )
        self.assertIn("104", "\n".join(printed))

    def test_gui_only_saves_two_independent_number_crops(self):
        self.assertEqual([name for name, _ in FIELDS], ["current", "permanent"])
        self.assertEqual(OUTPUT.parts[-2:], ("outputs", "back_digit_crops"))


if __name__ == "__main__":
    unittest.main()
