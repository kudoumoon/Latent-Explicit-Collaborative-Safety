import unittest

from wms.coordination import Feedback, decide, order
from wms.v4 import Proof


class Coordination(unittest.TestCase):
    def test_only_aligned_proofs_can_release(self):
        with self.assertRaises(ValueError):
            decide("a", Proof("b", "PASS", "free"), timely=True)
        p = Proof("a", "PASS", "touch", contact=True)
        self.assertEqual(decide("a", p, timely=False).state, "UNKNOWN")
        self.assertTrue(decide("a", p, timely=True).contact)
        self.assertEqual(decide("a", Proof("a", "REJECT", "hit"), timely=True).action, "STOP")

    def test_prefix_and_advisory(self):
        p = Proof("a", "UNKNOWN", "prefix", wait_until_s=.75)
        self.assertEqual(decide("a", p, timely=True).until, .75)
        warning = decide("a", p, timely=True, warning=True)
        self.assertEqual((warning.action, warning.state, warning.until), ("WARN", "UNKNOWN", None))

    def test_revisit_and_missing(self):
        def choose(alert, state, x=None):
            return order("a", 2, list(range(32)), list(range(32, 64)),
                         alert=alert, previous=state, revisit=x)
        self.assertEqual(len(choose(False, None)), 40)
        self.assertEqual(len(choose(True, None)), 64)
        for kind, width in [("supported", 40), ("possible", 64)]:
            h = Feedback("a", 1, kind, (1., 2., 3.))
            for x in (1, 34, 87):
                cols = choose(True, h, x)
                self.assertEqual(len(set(cols)), width)
                self.assertEqual(cols.count(x), 1)
        for h in (Feedback("b", 1, "missing"), Feedback("a", 2, "missing")):
            with self.assertRaises(ValueError):
                choose(True, h)
        with self.assertRaises(ValueError):
            choose(False, None, 99)

    def test_combination_does_not_displace_short_lists(self):
        from wms.coordination import combine
        g = list(range(64))
        h = g[:32] + list(range(61, 93))
        prev = Feedback('a', 1, 'possible', (0., 1., 1.))
        for alert, n in ((True, 48), (False, 64)):
            out = combine('a', 2, g, h, prev, alert=alert)
            self.assertEqual(len(set(out)), n)
            self.assertTrue(set(g[:40] + h[:40]) <= set(out))
        self.assertEqual(combine('a', 2, g, g, None, alert=False), g[:40])
        with self.assertRaises(ValueError):
            combine('b', 2, g, h, prev, alert=False)
