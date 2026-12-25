import unittest
import numpy as np

from experiments.E4_67C7F_relations.attribution import recovery
from experiments.E4_67C7F_relations.predict import fit_fold, risks, METHODS, USE


class Coverage(unittest.TestCase):
    def test_edge_check_excludes_short_intervals(self):
        e = np.full((1170, 2), -1)
        t = np.full((2, 390), -1)
        e[780:783, 0] = [27, 11, -1]
        t[1, :3] = [27, 24, 31]
        c, present, correct, rolled = recovery(e, t, 3)
        self.assertEqual([k.sum() for k in (c, present, correct, rolled)], [390, 3, 1, 1])
        self.assertTrue(c[780] and correct[780] and rolled[781])

    def test_two_fold_interface(self):
        rng = np.random.default_rng(56)
        raw, data = {}, {}
        for i in range(5):
            raw[i] = {c+l: rng.normal(size=(390, 12)) for c in 'HCAME' for l in ('15', '33')}
            rows = np.arange(390) < 20
            use = np.arange(34) >= 12
            q = np.zeros((34, 390, 80), np.uint8)
            q[USE, :20, :3] = rng.integers(1, 5, size=(33, 20, 3))
            d = dict(moves=rng.normal(size=(34, 2)), g=rng.normal(size=(390, 16)), group=i, q=q,
                     edge=rng.integers(-1, 390, size=(390, 2)))
            if i < 4:
                d.update(rows=rows, use=use, target=rng.normal(size=(20, 80)), hit=rng.random((20, 22)) > .5,
                         query=q[use][:, rows].transpose(1, 0, 2)/4., blocked=rng.random(22) > .5)
            data[i] = d
        tags = np.arange(12) % 4
        a, _, _ = fit_fold(raw, data, [0, 1], [2, 3], tags, False)
        b, _, _ = fit_fold(raw, data, [2, 3], [0, 1], tags, False)
        oof = {m: {**a[m], **b[m]} for m in a}
        pred, params, stats = fit_fold(raw, data, list(range(4)), [4], tags, True)
        self.assertTrue(stats['direct']['converged'])
        output = risks(data, list(range(4)), [4], oof, pred, params)[4]
        self.assertEqual(tuple(output), METHODS)
        for risk, top, peak in output.values():
            self.assertTrue(np.isfinite(risk[USE]).all())
            self.assertTrue((top[USE] < 20).all())
            self.assertTrue(np.isnan(peak[1]) and np.isnan(risk[1]) and top[1] == -1)
