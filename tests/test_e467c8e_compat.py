"""Small arithmetic fixtures for C8-E4 sealed-pair review."""
import json
import unittest

import numpy as np

from experiments.E4_67C8E_components.compat import assess, inspect_pair


class TestPairReview(unittest.TestCase):
    def test_fine_swap_and_coarse_tie(self):
        rays = np.zeros((2, 80), dtype=np.uint8)
        rays[:, 11] = 4
        h = np.zeros((2, 82))
        h[0, 12] = h[1, 11] = .25
        h[:, 80] = .75
        order = inspect_pair(rays, h)
        self.assertEqual(order['fine'], dict(pick=1, tie=False, values=[0., .25]))
        for k in ('coarse', 'middle'):
            self.assertEqual(order[k], dict(pick=0, tie=True, values=[.25, .25]))
        self.assertEqual(order['cover']['values'], [4., 4.])
        before = json.dumps(order, allow_nan=False)
        win = assess(order, [False, True])
        loss = assess(order, [True, False])
        self.assertEqual(win['only_second'], 1)
        self.assertEqual(win['scores']['fine']['gain'], 1)
        self.assertEqual(loss['scores']['fine']['loss'], 1)
        self.assertEqual(before, json.dumps(order, allow_nan=False))
        json.dumps(win, allow_nan=False)

    def test_missing_and_measured_zero_are_distinct(self):
        rays = np.ones((2, 80))
        h = np.zeros((2, 82))
        h[0, 81] = h[1, 80] = 1
        order = inspect_pair(rays, h)
        self.assertEqual(order['fine'], dict(pick=1, tie=False, values=[0., 0.]))
        self.assertEqual(order['cover']['pick'], 0)
        self.assertEqual(assess(order, [False, False])['scores']['fine']['positive'], 0)
        h[1, 80:] = [0, 1]
        order = inspect_pair(rays, h)
        result = assess(order, [False, False])
        for k in ('fine', 'coarse', 'middle'):
            self.assertEqual(order[k]['pick'], -1)
            self.assertEqual(result['scores'][k]['unknown'], 1)
            self.assertEqual(result['scores'][k]['swap'], 0)

    def test_one_address_and_bad_inputs(self):
        rays = np.ones((1, 80))
        h = np.zeros((1, 82))
        h[0, 0] = 1
        order = inspect_pair(rays, h)
        result = assess(order, [True])
        self.assertEqual((result['has_second'], result['only_first']), (0, 1))
        self.assertTrue(all(s['pick'] == 0 and not s['tie'] for s in order.values()))
        for r, t in [(rays, h/2), (rays, h[:, :81]), (rays*5, h), (rays/2, h),
                     (rays, h*np.nan)]:
            with self.assertRaises(ValueError):
                inspect_pair(r, t)
        with self.assertRaises(ValueError):
            assess(order, [True, False])
