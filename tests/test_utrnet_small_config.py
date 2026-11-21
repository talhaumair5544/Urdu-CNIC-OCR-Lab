"""UTRNet-Small setup contract, no pretrained weights or personal data."""
import unittest

from utrnet_small_infer import prepare_small_options, SMALL_WEIGHTS


class UTRNetSmallConfigTests(unittest.TestCase):
    def test_small_uses_unet_not_hrnet(self):
        opt = prepare_small_options(180, 400)
        self.assertEqual(opt.FeatureExtraction, "UNet")
        self.assertEqual(opt.SequenceModeling, "DBiLSTM")
        self.assertEqual(opt.Prediction, "CTC")
        self.assertEqual(opt.output_channel, 512)
        self.assertEqual(opt.imgH, 32)
        self.assertEqual(opt.imgW, 400)

    def test_experimental_mobile_width(self):
        self.assertEqual(prepare_small_options(180, 320).imgW, 320)

    def test_model_is_ignored_local_file(self):
        self.assertEqual(SMALL_WEIGHTS.parts[-3:],
                         ("models", "utrnet-small", "best_norm_ED.pth"))

    def test_invalid_width_rejected(self):
        with self.assertRaises(ValueError):
            prepare_small_options(180, 222)


if __name__ == "__main__":
    unittest.main()
