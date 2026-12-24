import unittest
import numpy as np
from experiments.E4_67C2_local.geometry import bank_check, sweep, addresses, observe


def moves():
    m = np.zeros((34, 2))
    m[:, 1] = 1
    m[1] = 0
    m[6:20, 0] = .5
    m[20:, 0] = -.5
    return m


class LocalGeometry(unittest.TestCase):
    def test_edges(self):
        p = np.array([[0, .205, 0], [0, .206, 0], [.195, .9, 0], [0, .8, .496],
                      [.5, 1, 0], [0, .45, 0]])
        hits = list(sweep(p, moves()))
        self.assertEqual(hits[0].tolist(), [1, 5])
        self.assertEqual(len(hits[1]), 0)
        self.assertIn(4, hits[6])
        self.assertNotIn(4, hits[20])
        b = moves()
        b[20, 0] += .1
        with self.assertRaises(ValueError):
            bank_check(b)

    def test_rays(self):
        k = np.array([[430., 0, 415.5], [0, 430, 239.5], [0, 0, 1]])
        t = np.eye(4)[None]
        t[0, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        w, g = addresses(k, t, moves())
        self.assertEqual(g.shape[0], 390)
        self.assertTrue(w[0].any())
        self.assertFalse(w[1].any())
        self.assertTrue(np.array_equal(w[6].reshape(15, 26, 80)[:, ::-1],
                                       w[20].reshape(15, 26, 80)))
        d = np.ones((1, 480, 832))
        d[:, :32, :32] = 0
        raw, _ = observe(k, t, moves(), np.zeros(d.shape+(3,)), d)
        self.assertTrue(np.all(raw['hist'].sum(1) == 1))
        self.assertEqual(raw['hist'][0, 81], 1)
        self.assertTrue(raw['unique'][0].any())
        self.assertFalse(raw['count'][1].any())
