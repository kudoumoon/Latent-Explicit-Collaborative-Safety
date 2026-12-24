import unittest

import numpy as np
import torch

from experiments.E4_67C5_value.signals import pool, differences
from experiments.E4_67C5_value.evaluate import assess, gain, fit, ridge, H
from experiments.E4_67C5_value.temporal import compare


class ValueTests(unittest.TestCase):
    def test_disjoint_folds(self):
        rng = np.random.default_rng(17)
        a = [dict(E=rng.normal(size=(2, 4)), RGB=rng.normal(size=(2, 1))) for _ in range(168)]
        b = [{k: rng.normal(size=(2, 2)) for k in (*H, 'vae')} for _ in a]
        y = rng.integers(0, 3, size=(168, 2))
        fold = np.arange(168)//28
        s, _ = fit(a, b, y, fold)
        y[fold == 2] += 3
        u, _ = fit(a, b, y, fold)
        for k in s:
            np.testing.assert_array_equal(s[k][fold == 2], u[k][fold == 2])
        self.assertFalse(np.allclose(s['RH'], s['wrong']))

    def test_no_opportunity(self):
        v, _ = ridge(np.ones((4, 2)), np.zeros(4), np.zeros((2, 2)))
        np.testing.assert_array_equal(v, [0, 0])

    def test_not_paid_for_unknown_or_false_reject(self):
        q = [[dict(decision=k) for k in ('PASS', 'UNKNOWN', 'PASS')]]*2
        y = dict(truth=[['PENETRATION', 'PENETRATION', 'CONTACT']]*2,
                 tiles=[dict(count=[1, 1, 1]), dict(count=[0, 0, 0])])
        np.testing.assert_array_equal(gain(q, y), [1, 0])
        c = assess(q, y, [0])
        self.assertEqual((c['fixed'], c['CONTACT_REJECT'], c['PENETRATION_UNKNOWN']), (1, 1, 1))

    def test_slot_address_and_update(self):
        z = torch.zeros((2, 30, 52, 2))
        z[0, :2, 2:4] = 1
        x = pool(z)
        self.assertEqual(x.sum(), 2.)
        self.assertEqual(x[0, 1, 0], 1.)
        u = differences(x[1], x[0], x[1], np.eye(2))
        np.testing.assert_array_equal(u['within'], u['update'])
        self.assertFalse(u['direct'].any())

    def test_pair_order(self):
        r = compare(np.arange(48), np.arange(48)[::-1])
        self.assertEqual(r['wins'], 24)
        self.assertEqual(r['fold'], [0., 0., 0., 1., 1., 1.])

    def test_vae_alignment(self):
        z = torch.zeros(1, 32, 4, 30, 52, dtype=torch.bfloat16)
        z[0, 5, 2, 28, 50] = 1.
        v = pool(z[0].permute(1, 2, 3, 0))
        self.assertEqual(v.shape, (4, 390, 32))
        self.assertEqual(v[2, 389, 5], .25)
        self.assertEqual(v.sum(), .25)
