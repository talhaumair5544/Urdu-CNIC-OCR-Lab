"""Synthetic EasyOCR Arabic-g1 Urdu recognition checks without personal OCR data."""
import unittest

from PIL import Image
import numpy as np
import torch

from easyocr_arabic_config import CHARACTERS, WEIGHTS_MD5, WEIGHTS_URL
from easyocr_arabic_puretorch import Model
from easyocr_urdu_line import greedy_ctc, easyocr_input, LINE_HEIGHT


class EasyOCRUrduTests(unittest.TestCase):
    def test_official_alphabet_includes_urdu_and_digits(self):
        self.assertIn("چ", CHARACTERS)
        self.assertIn("ے", CHARACTERS)
        self.assertIn("1", CHARACTERS)
        self.assertIn("7", CHARACTERS)
        self.assertIn("4", CHARACTERS)
        self.assertEqual(WEIGHTS_MD5, "993074555550e4e06a6077d55ff0449a")
        self.assertTrue(WEIGHTS_URL.startswith("https://github.com/JaidedAI/EasyOCR/"))

    def test_ctc_collapses_repeated_labels_but_not_digits(self):
        self.assertEqual(greedy_ctc([0, 1, 1, 0, 2], "چک"), "چک")
        self.assertEqual(greedy_ctc([1, 1, 0, 1], "چ"), "چچ")
        self.assertEqual(greedy_ctc([1, 2, 3], "174"), "174")
        with self.assertRaises(ValueError):
            greedy_ctc([99], "ا")

    def test_64px_resize_and_right_edge_padding(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            line = Path(d) / "line.png"
            Image.new("L", (120, 64), 220).save(line)
            tensor = easyocr_input(line, np, torch, Image, max_width=192)
            self.assertEqual(tensor.shape, (1, 1, 64, 192))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertAlmostEqual(float(tensor[0, 0, 0, 191]),
                                   float(tensor[0, 0, 0, 119]), places=6)
            with self.assertRaises(ValueError):
                easyocr_input(line, np, torch, Image, max_width=193)

    def test_standalone_model_preserves_weight_key_names(self):
        model = Model(input_channel=1, output_channel=512,
                      hidden_size=512, num_class=len(CHARACTERS)+1)
        keys = model.state_dict()
        self.assertIn("FeatureExtraction.ConvNet.conv0_1.weight", keys)
        self.assertIn("FeatureExtraction.ConvNet.layer1.0.conv1.weight", keys)
        self.assertIn("FeatureExtraction.ConvNet.layer4.2.conv2.weight", keys)
        self.assertIn("SequenceModeling.0.rnn.weight_ih_l0", keys)
        self.assertIn("SequenceModeling.1.linear.weight", keys)
        self.assertIn("Prediction.weight", keys)

    def test_standalone_model_synthetic_forward(self):
        torch.set_num_threads(2)
        model = Model(1, 512, 512, len(CHARACTERS)+1).eval()
        with torch.inference_mode():
            out = model(torch.zeros(1, 1, LINE_HEIGHT, 128), None)
        self.assertEqual(out.shape[0], 1)
        self.assertGreater(out.shape[1], 3)
        self.assertEqual(out.shape[2], len(CHARACTERS)+1)
        self.assertTrue(torch.isfinite(out).all().item())


if __name__ == "__main__":
    unittest.main()
