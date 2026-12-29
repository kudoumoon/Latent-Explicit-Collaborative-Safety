import unittest
import numpy as np

from experiments.E4_53_segment.kernel import kernel
from experiments.E4_58_reader.fit import design, references, routes, path_controls, intervene


class Readout(unittest.TestCase):
    def test_layout_and_eligibility(self):
        rows = design()
        references(rows)
        self.assertEqual(len(rows), 2592)
        for f in range(6):
            tr = [r for r in rows if r['fold'] != f and r['at_risk']]
            te = [r for r in rows if r['fold'] == f]
            self.assertEqual((len(tr), sum(r['onset'] for r in tr), len(te)), (1920, 400, 432))
            self.assertFalse({r["layout"] for r in te} & {r["layout"] for r in tr})

    def test_held_feature_exchange(self):
        rng = np.random.default_rng(458)
        b, p = rng.normal(size=(2, 12, 7))
        bp, pp = b @ b.T, p @ p.T
        tr, te = np.arange(6), np.arange(6, 12)
        rev = routes(12)
        self.assertTrue(np.array_equal(rev[rev], np.arange(12)))
        wrong, avg = path_controls(pp, rev)
        np.testing.assert_allclose(wrong, p[rev] @ p[rev].T)
        np.testing.assert_allclose(avg, avg[rev])
        for source in [te, rev[te], None]:
            x = p.copy()
            x[te] = p[source] if source is not None else 0.
            expected = kernel((bp+x@x.T)/2, tr)[te]
            np.testing.assert_allclose(intervene(bp, pp, tr, te, source), expected, atol=1e-10)
