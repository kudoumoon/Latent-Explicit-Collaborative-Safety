"""Contract probes only, no simulated performance figures."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_69_system.v4_posts import PostReview, permit


def review(q=.625, probe=False):
    state = q, .6, np.array([1., 0.]), np.ones((2, 2)), np.arange(64), {}
    return PostReview(None, state, None, 4, 8, probe=probe)


def send(r, order, *, delay=1):
    return r.receive(order.token, order.sampled, order.columns, [1.]*len(order.columns),
                     committed_ns=order.cutoff_ns-delay)


class PostContract(unittest.TestCase):
    def test_late_cannot_enable_motion(self):
        r = review()
        order = r.issue(0, 1)
        with patch.object(permit, "verify") as solver:
            self.assertEqual(send(r, order, delay=0).reason, "late")
            solver.assert_not_called()
        self.assertEqual(len(r.paid[0]["cols"]), 8)
        with self.assertRaises(ValueError):
            send(r, order)

    def test_single_outstanding_and_address(self):
        r = review()
        order = r.issue(3, 3)
        with self.assertRaises(ValueError):
            r.issue(3, 3)
        for key, t, cols in [(order.token, .4, order.columns),
                             ((4, 9, 1, 3), .5, order.columns),
                             (order.token, .5, order.columns[::-1])]:
            with self.assertRaises(ValueError):
                r.receive(key, t, cols, [1.]*8, committed_ns=6)
        with self.assertRaises(ValueError):
            r.receive(order.token, .5, order.columns, [np.nan]*8, committed_ns=6)

    def test_short_extension_uses_25ms_and_same_address(self):
        r = review(probe=True)
        def unknown(target):
            return dict(state="UNKNOWN", contact=False, more=target is not None), target
        responses = [unknown(None), unknown(.70), unknown(.75), unknown(None)]
        with patch.object(permit, "verify", side_effect=responses):
            for i, (time, width) in enumerate([(.47, 4), (.5, 8), (.675, 24), (.725, 24)]):
                order = r.issue(i*10**9, i*10**9+1)
                self.assertAlmostEqual(order.sampled, time)
                self.assertEqual(order.columns, tuple(range(width)))
                ans = send(r, order)
                self.assertEqual(ans.wait_until_s, responses[i][1])
        self.assertTrue(r.closed)
        with self.assertRaises(ValueError):
            r.issue(5*10**9, 5*10**9+1)

    def test_late_first_window_no_probe(self):
        with self.assertRaises(ValueError):
            review(.75, True)
        r = review(.75)
        self.assertEqual(len(r.issue(1, 2).columns), 64)
