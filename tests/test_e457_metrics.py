import unittest
import numpy as np

from experiments.E4_56_flow.paths import Field
from experiments.E4_57_pair.metrics import contrast, normalize, rescore, maps, cumulative


class Metrics(unittest.TestCase):
    def test_prefix_per_path(self):
        h = np.array([[.4, .2, .1], [.1, .1, .1]])
        np.testing.assert_allclose(cumulative(h), [[.4, .52, .568], [.1, .19, .271]])
        with self.assertRaises(ValueError):
            cumulative([.1, np.nan, .2])

    def test_kernel_replay(self):
        rng = np.random.default_rng(457)
        for use_action in (True, False):
            t, x, a = rng.normal(size=(11, 8)), rng.normal(size=(6, 8)), rng.normal(size=11)
            act = (rng.normal(size=(11, 4)), rng.normal(size=(6, 4))) if use_action else None
            f = Field(t, x, a, act)
            names = ("train", "test", "scale", "dist", "weight", "factor", "derivative")
            z = {k+"0": getattr(f, k) for k in names}
            dx = rng.normal(size=(2, 6, 8))
            pred = rescore(z, dx, np.arange(6), 0)
            ref = [Field(t, x+v, a, act).scores-f.scores for v in dx]
            np.testing.assert_allclose(pred, ref, atol=1.e-11, rtol=0)

    def test_exchange(self):
        window = np.zeros((6, 6240))
        window[:3, 1] = 1.
        window[3:, 11] = 1.
        area = window[[0, 3]]
        base = window.reshape(6, 4, 30, 52)
        score = np.array([np.roll(base, i, axis=-1).reshape(6, -1) for i in (0, 4, -4)])
        out = maps(dict(window=window, attention=window, score=score, value=np.ones(6240)))
        self.assertEqual(contrast(out["original"], 0, 0, 1, area)[-1], 12480)
        self.assertEqual(contrast(out["original"], 1, 0, 2, area)[-1], -12480)
        self.assertEqual(contrast(out["value"], 1, 0, 1, area)[-1], 0.)
        for shift in ("plus", "minus"):
            np.testing.assert_array_equal(out["v"+shift], out["original"])
            self.assertEqual(contrast(out[shift], 0, 0, 1, area)[-1], 0.)
        with self.assertRaises(ValueError):
            normalize(np.zeros_like(window))
