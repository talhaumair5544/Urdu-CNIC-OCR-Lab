"""Unit tests for MIT-licensed third-party Urdu CRNN portable Termux inference.

Only synthetic images and model-initialization. No identity records or weights.
"""
import unittest

import numpy as np
import torch
from PIL import Image

from hassan_crnn_puretorch import EnhancedUrduCRNN
from hassan_urdu_crnn import read_vocabulary, DEFAULT_VOCAB, greedy_ctc, MODEL_IMAGE_SIZE


class HassanCRNNTests(unittest.TestCase):
    def test_original_vocab_matches_public_line_checkpoint_classes(self):
        vocab = read_vocabulary(DEFAULT_VOCAB)
        self.assertEqual(len(vocab), 145)
        self.assertEqual(vocab[0], "")
        self.assertIn("ب", vocab.values())
        self.assertIn("گ", vocab.values())

    def test_greedy_ctc_blanks_repetitions_and_digits(self):
        vocab = {0: "", 1: "چ", 2: "ک", 3: "1", 4: "7", 5: "4"}
        self.assertEqual(greedy_ctc([0, 1, 1, 0, 2], vocab), "چک")
        self.assertEqual(greedy_ctc([0, 3, 3, 0, 4, 0, 5], vocab), "174")
        with self.assertRaises(ValueError):
            greedy_ctc([10], vocab)

    def test_portable_layer_keys_match_torchvision_model_names(self):
        model = EnhancedUrduCRNN(vocab_size=145)
        keys = set(model.state_dict())
        self.assertIn("backbone.0.weight", keys)
        self.assertIn("backbone.1.running_mean", keys)
        self.assertIn("backbone.4.0.conv1.weight", keys)
        self.assertIn("backbone.5.0.downsample.0.weight", keys)
        self.assertIn("conv_bridge.4.weight", keys)
        self.assertIn("rnn.weight_ih_l0", keys)
        self.assertIn("rnn.weight_ih_l0_reverse", keys)
        self.assertIn("embedding.weight", keys)
        self.assertEqual(model.backbone[5][0].conv1.stride, (2, 1))
        self.assertEqual(model.backbone[5][0].downsample[0].stride, (2, 1))

    def test_pure_torch_resnet_crnn_output_ctc_shape(self):
        torch.set_num_threads(2)
        model = EnhancedUrduCRNN(vocab_size=145).eval()
        with torch.inference_mode():
            scores = model(torch.zeros((1, 1, *MODEL_IMAGE_SIZE)))
        self.assertEqual(scores.ndim, 3)
        self.assertEqual(scores.shape[1], 1)
        self.assertEqual(scores.shape[2], 145)
        self.assertGreater(scores.shape[0], 5)
        self.assertTrue(torch.isfinite(scores).all().item())

    def test_no_horizontal_flip_required_for_author_line_model(self):
        self.assertEqual(MODEL_IMAGE_SIZE, (32, 384))

    def test_line_vocab_rejects_wrong_classes(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text('{"idx2char": {"0": "", "1": "ا"}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_vocabulary(p)


if __name__ == "__main__":
    unittest.main()
