"""Pure offline tests for zoomed Box 6-only re-crop; no real CNIC photo."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from front_crop_gui import map_rect
from six_box_digit_recrop import save_new_pair
from six_box_digit_verify import unique_check_dir
from six_box_digit_enhance import proposed_numeric_token, summary


def synthetic_digits() -> Image.Image:
    image = Image.new("RGB", (110, 45), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 12, 90, 38), outline="black", width=2)
    draw.line((24, 28, 76, 28), fill="black", width=3)
    return image


class OnlyBox6RecropTests(unittest.TestCase):
    def test_map_zoom_3x_to_original_pixels_exactly(self):
        got = map_rect(
            (120, 30), (300, 120), (600, 180), (200, 60)
        )
        self.assertEqual(got, (40, 10, 100, 40))

    def test_reverse_direction_selection(self):
        result = map_rect(
            (300, 120), (120, 30), (600, 180), (200, 60)
        )
        self.assertEqual(result, (40, 10, 100, 40))

    def test_selection_too_small_rejected(self):
        with self.assertRaises(ValueError):
            map_rect((10, 10), (14, 12), (600, 180), (200, 60))

    def test_new_pair_reuses_previous_current_exactly(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            previous_dir = folder / "digit_checks" / "check_older"
            previous_dir.mkdir(parents=True)
            current = previous_dir / "current.png"
            previous_permanent = previous_dir / "permanent.png"
            synthetic_digits().save(current)
            Image.new("RGB", (110, 45), "white").save(previous_permanent)
            current_before = current.read_bytes()
            permanent_before = previous_permanent.read_bytes()

            new_permanent = synthetic_digits().copy()
            new_permanent.putpixel((25, 20), (42, 42, 42))
            pair = save_new_pair(folder, current, new_permanent)

            self.assertNotEqual(pair["permanent"].parent, previous_dir)
            self.assertEqual(pair["current"].read_bytes(), current_before)
            self.assertEqual(current.read_bytes(), current_before)
            self.assertEqual(previous_permanent.read_bytes(), permanent_before)
            self.assertTrue(pair["permanent"].exists())
            self.assertEqual(pair["permanent"].parent, pair["current"].parent)

    def test_cancelled_review_never_creates_files(self):
        # The only persistence entrypoint requires a concrete PIL crop.
        with TemporaryDirectory() as d:
            folder = Path(d)
            current = folder / "current.png"
            synthetic_digits().save(current)
            with self.assertRaises(ValueError):
                save_new_pair(folder, current, None)
            self.assertFalse((folder / "digit_checks").exists())

    def test_missing_current_does_not_write_permanent(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaises(ValueError):
                save_new_pair(folder, folder/"absent.png", synthetic_digits())
            self.assertFalse((folder / "digit_checks").exists())

    def test_new_checks_never_overwrite_existing_run(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            prev = folder / "current.png"
            synthetic_digits().save(prev)
            first = save_new_pair(folder, prev, synthetic_digits())
            second = save_new_pair(folder, prev, synthetic_digits())
            self.assertNotEqual(first["current"], second["current"])
            self.assertTrue(first["current"].exists())
            self.assertTrue(second["current"].exists())

    def test_no_automatic_correction_of_pu174(self):
        report = proposed_numeric_token("Pu174")
        self.assertEqual(report["raw_private"], "Pu174")
        self.assertFalse(report["numeric_shape_valid"])
        self.assertFalse(report["approved"])
        self.assertFalse(report["may_replace_raw"])

    def test_multi_variant_agreement_still_not_approved(self):
        verdict = summary([
            proposed_numeric_token("174"),
            proposed_numeric_token("174"),
            proposed_numeric_token("174"),
        ])
        self.assertEqual(verdict["clean_variants"], 3)
        self.assertFalse(verdict["approved"])
        self.assertTrue(verdict["human_image_check_required"])


if __name__ == "__main__":
    unittest.main()
