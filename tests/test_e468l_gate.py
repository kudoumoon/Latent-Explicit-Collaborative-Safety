import unittest

import numpy as np
from experiments.E4_68L_evidence.gate import bind, contrast, logistic, route, signals


class TestGate(unittest.TestCase):
    def test_receipts_do_not_merge_sources(self):
        old = np.zeros((1, 3, 4, 2, 3), bool)
        old[0, :, 0, 0, 0] = True
        old[0, 1, 3, 1, 1] = True
        bits = {k: np.zeros(old.shape[:-1], bool)
                for k in ('hit','unknown','refute','surviving','fresh_old','moving','center_flow')}
        drop = np.zeros_like(old[..., :2])
        drop[0, 1:, 0, 0, 0] = True
        bits['unknown'][0, 0] = True
        addr = np.array([[3, 10, 12, 19]])
        flags, _ = signals(dict(ids=addr, center=old),
                           dict(ids=addr, old=old[..., :2], now=old[..., 2], drop=drop, **bits))
        np.testing.assert_array_equal(flags['isolated'], [[False, False, True]])
        np.testing.assert_array_equal(flags['drop'], [[False, True, True]])

    def test_binding(self):
        v = np.arange(4, dtype=float)[None, None, :]
        m = np.zeros((1, 1, 4, 2, 4))
        data = dict(site=v, vote=v, pair=v)
        self.assertFalse(bind(data, m).any())
        m[:, :, 0, 0, 0] = 1
        self.assertGreater(bind(data, m, 1)[0, 0, 0], bind(data, m)[0, 0, 0])
        self.assertFalse(bind(data, m)[0, 0, 3:].any())

    def test_contrasts_and_sign(self):
        x = np.column_stack(([1., 1., 1., 1.], [0., 1., 9., 9.]))
        y = np.array([False, True, True, True])
        pairs = contrast(x, y, np.array([0, 0, 1, 1]))
        self.assertEqual(len(pairs), 1)
        np.testing.assert_array_equal(pairs[0], [[0, 1]])
        w, _ = logistic(x, y, pairs)
        self.assertGreater(w[1], 0)

    def test_ensemble_routes_after_pool(self):
        scores = np.array([[.1], [.84], [.6], [.51]])[:, :, None]
        both = np.broadcast_to(np.array([.12, .89])[None, :, None, None], (3, 2, 1, 1)).copy()
        seed, avg = route(both, scores, [0])
        np.testing.assert_allclose(seed[:, 0, 0], [.12, .89, .89])
        self.assertAlmostEqual(avg.item(), .89)
        both[0, 1] = np.nan
        self.assertAlmostEqual(route(both, scores, [0])[1].item(), .51)
