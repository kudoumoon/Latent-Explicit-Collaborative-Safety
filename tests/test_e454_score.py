import unittest

import numpy as np

from experiments.E4_53_segment.metrics import streams
from experiments.E4_53_segment.scene import STATES
from experiments.E4_54_phase.score import intervals, pair, phase_errors


class ScoringTests(unittest.TestCase):
    def test_path_controls_and_thresholds(self):
        risk = np.full((9, 2), .2)
        risk[STATES.index("UX"), 0] = .90
        risk[STATES.index("UV"), 0] = .40
        risk[STATES.index("VX"), 1] = .50
        risk[STATES.index("VU"), 1] = .80
        risk[STATES.index("UU"), 1] = .48
        risk[STATES.index("VV"), 1] = .99  # excluded from the U and V negative sets
        u, v = (pair(risk, own, risk >= .5) for own in "UV")
        self.assertEqual((u["lost"], u["double"], u["positive"], u["clean"]), (1, 0, 1, 0))
        self.assertAlmostEqual(u["change"], -.5)
        self.assertEqual((v["double"], v["clean"], v["positive"]), (1, 1, 1))
        self.assertAlmostEqual(v["margin"], .02)
        p = np.array([[.8, .79, .91]])
        _, x, mass, warn = streams("prediction", p)
        np.testing.assert_array_equal(warn, [[False, True, False]])
        np.testing.assert_allclose(x, [[.2, .21, .09]])
        self.assertIsNone(mass)

    def test_mean_is_zero_temporal_residual(self):
        rng = np.random.default_rng(322)
        color, coarse = rng.normal(size=(2, 8, 27))
        values = dict(color=color, coarse=coarse)
        for key in ("b33", "vae"):
            for phase in ("mean", "align", "reverse"):
                values[key+"_"+phase] = rng.normal(size=(8, 27))
        errors = phase_errors(values)
        np.testing.assert_allclose(errors["vae_residual_mean"], ((color-coarse)**2).mean(1))

    def test_synchronized_bootstrap(self):
        ids = list(range(24))
        records = {"b33_align": {i: {"margin": float(i)} for i in ids},
                   "b33": {i: {"margin": float(i)-.25} for i in ids}}
        diff, = [row for row in intervals(records, ids) if "minus" in row["comparison"]]
        self.assertEqual([diff[k] for k in ("estimate", "lo", "hi")], [.25]*3)
