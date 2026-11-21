"""No weights, torch or private data required: fast-mode computational graph contract."""
import unittest
from types import SimpleNamespace

from utrnet_large_infer import forward_fast_no_dropout


class FakeTensor:
    def __init__(self, log):
        self.log = log
    def permute(self, *shape):
        self.log.append(("permute", shape))
        return self
    def squeeze(self, axis):
        self.log.append(("squeeze", axis))
        return self
    def contiguous(self):
        self.log.append(("contiguous",))
        return self


class FastModeContractTests(unittest.TestCase):
    def test_one_sequence_pass_without_temporal_dropout(self):
        log = []
        def fn(name):
            def call(x):
                log.append((name,))
                return x
            return call
        model = SimpleNamespace(
            FeatureExtraction=fn("feature"),
            AdaptiveAvgPool=fn("pool"),
            SequenceModeling=fn("sequence"),
            Prediction=fn("prediction"),
        )
        output = forward_fast_no_dropout(model, FakeTensor(log))
        self.assertIsInstance(output, FakeTensor)
        self.assertEqual(log, [
            ("feature",), ("permute", (0, 3, 1, 2)),
            ("pool",), ("squeeze", 3),
            ("sequence",), ("contiguous",), ("prediction",),
        ])


if __name__ == "__main__":
    unittest.main()
