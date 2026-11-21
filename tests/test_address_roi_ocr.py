"""Pure image-geometry tests; no private identity documents."""
import unittest
from address_roi_ocr import convert_fractional_crop, parse_zone


class CropGeometryTests(unittest.TestCase):
    def test_current(self):
        self.assertEqual(
            convert_fractional_crop(3000, 1727, (0, 0.07, 0.69, 0.38)),
            "2070x656+0+121",
        )

    def test_permanent(self):
        self.assertEqual(
            convert_fractional_crop(3000, 1727, (0, 0.49, 0.69, 0.4)),
            "2070x691+0+846",
        )

    def test_outside(self):
        with self.assertRaises(ValueError):
            convert_fractional_crop(3000, 1727, (0.7, 0.1, 0.5, 0.1))

    def test_override_parse(self):
        self.assertEqual(parse_zone("0,0.2,0.5,0.3"), (0, 0.2, 0.5, 0.3))


if __name__ == "__main__":
    unittest.main()
