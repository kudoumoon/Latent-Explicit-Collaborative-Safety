import unittest

import numpy as np

from experiments.E4_53_segment.kernel import predict
from experiments.E4_54_phase.reader import PRIMARY, SECOND, CONTROLS, decode_phase, fit_models


class ReadoutTests(unittest.TestCase):
    def test_temporal_contraction(self):
        rng = np.random.default_rng(401)
        w = rng.normal(size=(2, 3, 3, 3, 4, 9))
        d = rng.normal(size=(9, 4, 3))
        value = decode_phase(w, d.reshape(9, 12))
        for key, coeff in (("align", d), ("reverse", d[:, ::-1])):
            direct = sum(w[..., i, :] @ coeff[:, i] for i in range(4))*.25
            np.testing.assert_allclose(value[key], direct.reshape(6, 27), atol=1e-12)
        avg = w.mean(-2) @ d.mean(1)
        np.testing.assert_allclose(value["mean"], avg.reshape(6, 27), atol=1e-12)
        simultaneous = decode_phase(w[..., ::-1, :], d[:, ::-1].reshape(9, 12))
        np.testing.assert_allclose(value["align"], simultaneous["align"], atol=1e-12)

    def test_frozen_predictions(self):
        rng = np.random.default_rng(405)
        tr = np.array([0, 1, 3, 4, 5, 8, 9, 10, 11, 12])
        y = np.arange(10) % 2
        test = np.array([13, 14, 15])
        v = {k: rng.normal(size=(16, 6)) for k in ("action", "b33", "vae")}
        e = {k+"_"+t: rng.normal(size=(16, 27)) for k in ("b33", "vae")
             for t in ("align", "mean", "reverse")}
        scores, fit, state = fit_models(tr, y, test, v, e, True)
        self.assertEqual(set(scores), set(PRIMARY))
        self.assertNotIn("frozen_reverse", fit)
        for name in ("align", "reverse", "mean"):
            blocks, probes = [], []
            for base, alt, weight in ((v["action"], v["action"], .5), (v["b33"], v["b33"], .25),
                                      (e["b33_align"], e["b33_"+name], .25)):
                c = base[tr].mean(0)
                gain = np.sqrt(weight/np.mean(np.sum((base[tr]-c)**2, axis=1)))
                blocks.append((base[tr]-c)*gain)
                probes.append((alt[test]-c)*gain)
            u, x = np.hstack(blocks), np.hstack(probes)
            sq = ((x[:, None, :]-u)**2).sum(-1)
            k = 1 + .5*(x@u.T + np.exp(-.5*sq))
            np.testing.assert_allclose(scores["b33_align" if name == "align" else "frozen_"+name],
                                       predict(k, state["alpha_b33_align"]), atol=1e-12, rtol=0)
        for key in ("current", "rgb", "rgb_exact"):
            v[key] = rng.normal(size=(16, 36))
        v["p"] = rng.uniform(size=16)
        ctrl, _, _ = fit_models(tr, y, test, v, e, False)
        self.assertEqual(set(ctrl), set(SECOND+CONTROLS))
        np.testing.assert_equal(ctrl["prediction"], v["p"][test])
