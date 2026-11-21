"""Fast-mode stage profiler contract: model-free and no private images."""
import unittest
from types import SimpleNamespace

from utrnet_large_infer import forward_fast_profiled


class FakeTensor:
    def __init__(self, events):
        self.events = events

    def permute(self, *shape):
        self.events.append(("permute", shape))
        return self

    def squeeze(self, n):
        self.events.append(("squeeze", n))
        return self

    def contiguous(self):
        self.events.append(("contiguous",))
        return self


class ProfilerTests(unittest.TestCase):
    def test_profile_keeps_fast_path_layer_order(self):
        events = []

        def layer(name):
            def run(tensor):
                events.append((name,))
                return tensor
            return run

        time_steps = iter(range(8))
        def clock():
            return next(time_steps)

        model = SimpleNamespace(
            FeatureExtraction=layer("hrnet"),
            AdaptiveAvgPool=layer("pool"),
            SequenceModeling=layer("dbilstm"),
            Prediction=layer("head"),
        )
        result, profile = forward_fast_profiled(model, FakeTensor(events), clock)
        self.assertIsInstance(result, FakeTensor)
        self.assertEqual(events, [
            ("hrnet",), ("permute", (0, 3, 1, 2)),
            ("pool",), ("squeeze", 3),
            ("dbilstm",), ("contiguous",), ("head",),
        ])
        self.assertEqual(set(profile),
                         {"hrnet_ms", "pool_ms", "dbilstm_ms", "ctc_head_ms"})
        self.assertTrue(all(v == 1000 for v in profile.values()))


if __name__ == "__main__":
    unittest.main()
