"""Pure standard-library compatibility checks. No personal data or actual weights."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from utrnet_large_infer import ctc_decode, glyphs_from_file, prepare_model_options
from line_crop_tool import box_from_fraction, parse_box


class UTRNetLargeContractTests(unittest.TestCase):
    def test_glyphs_match_official_concat(self):
        with TemporaryDirectory() as folder:
            sample=Path(folder)/"glyphs.txt"
            sample.write_text("ا\nب\nپ\n",encoding="utf8")
            self.assertEqual(glyphs_from_file(sample),"ابپ ")

    def test_ctc_repeats_and_blank(self):
        self.assertEqual(ctc_decode([0,1,1,0,1,2,2,0,3],"ابپ "),"اابپ")

    def test_ctc_out_of_bounds(self):
        with self.assertRaises(ValueError):
            ctc_decode([99],"اب")

    def test_config_is_large_architecture(self):
        config=prepare_model_options(181)
        self.assertEqual((config.FeatureExtraction,config.SequenceModeling,config.Prediction),
                         ("HRNet","DBiLSTM","CTC"))
        self.assertEqual((config.imgH,config.imgW,config.output_channel),(32,400,32))

    def test_crop_coordinates(self):
        self.assertEqual(box_from_fraction((3000,1727),(.0,.0,.6,.1)),(0,0,1800,173))
        with self.assertRaises(ValueError):
            box_from_fraction((3000,1727),(.5,.7,.6,.4))

    def test_crop_parse(self):
        self.assertEqual(parse_box("current_1:0.01,0.02,0.6,0.1"),
                         ("current_1",(.01,.02,.6,.1)))


if __name__=="__main__":
    unittest.main()
