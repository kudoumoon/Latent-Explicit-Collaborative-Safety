import unittest

import numpy as np
from scipy.optimize import approx_fprime
import torch

from experiments.E4_68M_relations import event_fit as ef


class TestEventFit(unittest.TestCase):
    def test_censor(self):
        o = dict(first_penetration=np.array([['none', 'static', 'active', 'active']]),
                 y=np.array([[0, 1, 1, 1]], bool),
                 first_penetration_s=np.array([[[np.nan]*2, [.25, .25], [.4, .7], [.5, .5]]]))
        m = ef.targets(o, [0])
        self.assertEqual(np.nonzero(m)[1].tolist(), [0, 1, 5, 6, 5])

    def test_gradient_and_fit(self):
        rng = np.random.default_rng(6830)
        x = torch.tensor(rng.normal(size=(60, 7)))
        labels = np.eye(7, dtype=bool)[np.arange(20) % 7]
        labels[5, 6] = True
        v = rng.normal(size=20)
        def obj(q):
            return ef.objective(q, x, torch.tensor(labels))
        diff = approx_fprime(v, lambda u: obj(u)[0], 1.e-7)
        np.testing.assert_allclose(diff, obj(v)[1], atol=1.e-5, rtol=1.e-5)
        coef, meta = ef.fit(x, labels)
        self.assertTrue(meta['success'])
        self.assertLess(obj(coef)[0], obj(np.zeros_like(v))[0])

    def test_only_training_norm_and_output(self):
        rng = np.random.default_rng(12)
        v = dict(movement=rng.normal(size=(3, 34, 3, 8)), scene=rng.normal(size=(3, 3, 11)))
        names = ('movement', 'scene')
        tr = np.array([0, 1])
        d, norms = ef.prepare(v, names, tr, 'cpu')
        np.testing.assert_allclose(d.mean(0), 0., atol=1.e-12)
        self.assertAlmostEqual(float(d.square().sum(1).mean()), 2.)
        weights = rng.normal(size=44)
        r = ef.predict(v, names, tr, 'cpu', norms, weights)
        np.testing.assert_allclose(r.reshape(-1, 7), ef.scores(d, torch.tensor(weights)))
        self.assertEqual(r.shape, (2, 34, 7))
        self.assertTrue(np.all(r[..., 0] == 0))
