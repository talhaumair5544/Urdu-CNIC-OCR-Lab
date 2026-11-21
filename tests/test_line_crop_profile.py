"""Review-only geometry tests for sample CNIC, no identity information."""
import unittest
from line_crop_tool import SAMPLE_2025, PROFILES, box_from_fraction


class Sample2025BoxesTests(unittest.TestCase):
    def test_all_four_lines_are_present(self):
        self.assertEqual(
            set(SAMPLE_2025),
            {"current_1", "current_2", "permanent_1", "permanent_2"},
        )
        self.assertIn("generic", PROFILES)

    def test_positions_for_observed_3000x1727_image(self):
        self.assertEqual(box_from_fraction((3000, 1727), SAMPLE_2025["current_1"]),
                         (570, 69, 2220, 247))
        self.assertEqual(box_from_fraction((3000, 1727), SAMPLE_2025["current_2"]),
                         (570, 242, 2085, 423))
        self.assertEqual(box_from_fraction((3000, 1727), SAMPLE_2025["permanent_1"]),
                         (570, 535, 2220, 699))
        self.assertEqual(box_from_fraction((3000, 1727), SAMPLE_2025["permanent_2"]),
                         (570, 705, 2085, 889))

    def test_exclude_left_portrait_and_right_qr_on_this_layout(self):
        for zone in SAMPLE_2025.values():
            left, top, right, bottom = box_from_fraction((3000, 1727), zone)
            self.assertGreaterEqual(left, 570)
            self.assertLessEqual(right, 2220)
            self.assertGreater(bottom, top)

    def test_do_not_use_this_profile_as_generic(self):
        self.assertNotEqual(SAMPLE_2025["current_1"], PROFILES["generic"]["current_1"])


if __name__ == "__main__":
    unittest.main()
