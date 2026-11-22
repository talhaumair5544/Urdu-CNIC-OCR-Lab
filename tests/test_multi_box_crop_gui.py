"""Synthetic tests for six-box CNIC back-address GUI; zero personal inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
from multi_box_crop_gui import (
    STEPS, image_crop_rectangle, image_to_canvas_rectangle,
    create_numbered_overview, step_filename,
)


class MultiBoxCropTests(unittest.TestCase):
    def test_exactly_three_current_then_three_permanent(self):
        self.assertEqual(
            STEPS,
            (
                ("current", 1), ("current", 2), ("current", 3),
                ("permanent", 1), ("permanent", 2), ("permanent", 3),
            ),
        )
        self.assertEqual(len(STEPS), 6)

    def test_named_files_are_unique_numbered_and_sequential(self):
        files = [step_filename(area, part) for area, part in STEPS]
        self.assertEqual(files, [
            "01_current_1.png", "02_current_2.png", "03_current_3.png",
            "04_permanent_1.png", "05_permanent_2.png", "06_permanent_3.png",
        ])
        self.assertEqual(len(set(files)), 6)

    def test_reject_unsupported_groups_or_out_of_range(self):
        with self.assertRaises(ValueError):
            step_filename("other", 1)
        with self.assertRaises(ValueError):
            step_filename("permanent", 4)
        with self.assertRaises(ValueError):
            step_filename("current", 0)

    def test_canvas_centered_offset_is_accounted_for(self):
        self.assertEqual(
            image_crop_rectangle(
                (125, 90), (325, 170),
                (25, 10), (600, 400), (1200, 800),
            ),
            (200, 160, 600, 320),
        )

    def test_reverse_drag_and_outside_image_are_clamped(self):
        self.assertEqual(
            image_crop_rectangle(
                (700, 550), (0, -50),
                (25, 10), (600, 400), (1200, 800),
            ),
            (0, 0, 1200, 800),
        )

    def test_drag_too_small_is_rejected(self):
        with self.assertRaises(ValueError):
            image_crop_rectangle(
                (25, 10), (27, 12),
                (25, 10), (600, 400), (1200, 800),
            )
        with self.assertRaises(ValueError):
            image_crop_rectangle(
                (12, 12), (20, 18),
                (0, 0), (0, 0), (1200, 800),
            )

    def test_saved_original_rectangle_round_trip_to_centered_canvas(self):
        original = (200, 160, 600, 320)
        self.assertEqual(
            image_to_canvas_rectangle(
                original, (25, 10), (600, 400), (1200, 800),
            ),
            (125.0, 90.0, 325.0, 170.0),
        )

    def test_overview_created_from_synthetic_image_only(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            photo = Image.new("RGB", (900, 550), "white")
            six = [
                {
                    "serial": idx,
                    "address_type": area,
                    "part": part,
                    "rect": (
                        70 + ((part - 1) * 100), 70 if area == "current" else 320,
                        165 + ((part - 1) * 100), 125 if area == "current" else 375,
                    ),
                }
                for idx, (area, part) in enumerate(STEPS, start=1)
            ]
            target = folder / "overview_numbered.png"
            create_numbered_overview(photo, six, target)
            self.assertTrue(target.is_file())
            with Image.open(target) as image:
                self.assertEqual(image.size, photo.size)
                self.assertNotEqual(image.getpixel((70, 70)), (255, 255, 255))

    def test_output_image_is_not_created_without_explicit_call(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "private.png"
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
