import unittest
import numpy as np

from experiments.E4_68M_relations import relay_factor as rf


class Factors(unittest.TestCase):
    def test_intervention(self):
        edge = (np.array([0, 0]), np.array([1, 2]), np.ones(2))
        mass = np.tile([.25, .75, .25], (3, 1))
        d = np.broadcast_to(np.array([0., 1., -1.])[None, :, None], (3, 3, 3))
        inp = (edge, mass > 0, d, mass, np.full(3, .5), np.ones(3))
        series, gaps = rf.mix(*inp)
        self.assertEqual(gaps, 6)
        self.assertEqual(series['neighbour'][0, 0, 0], .5)
        self.assertEqual(series['rr'][0, 0, 0], 0)
        self.assertEqual(series['pr'][0, 0, 0], 0)
        self.assertEqual(series['rp'][0, 0, 0], .25)
        self.assertEqual(series['pp'][0, 0, 0], .375)
        self.assertTrue((series['pp'][:, 1:] == d[:, 1:]).all())
        same, _ = rf.mix(*inp, np.array([True, True, False]))
        self.assertEqual(same[0, 0, 0], .75)

    def test_time_is_not_channel(self):
        e = (np.array([0, 1]), np.array([1, 0]), np.ones(2))
        d = np.arange(18, dtype=float).reshape(3, 2, 3)
        p = np.array([[.2, .8], [.3, .7], [.4, .6]])
        v, _ = rf.mix(e, p > 0, d, p, np.full(3, .5), np.ones(2))
        np.testing.assert_allclose(v['neighbour'], d[:, ::-1])
        np.testing.assert_allclose(v['pp'], d*p[..., None]+d[:, ::-1]*(1-p[..., None]))

    def test_table(self):
        x = np.arange(8)
        self.assertEqual(rf.table(x > 3, x % 4 > 1, x % 2 == 1), [1]*8)
