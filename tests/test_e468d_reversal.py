import unittest
from experiments.E4_68D_update import reversal as r


class TestCounterfactual(unittest.TestCase):
    def test_endpoints(self):
        args = 0, 1, 2
        for scene in r.SCENES:
            for t in (0., .5, .625):
                before = scene if t else 'outward'
                actual = r.branch(*args, before, scene, t, .625)
                for value, q in zip(actual, [None, .625]):
                    self.assertAlmostEqual(value, r.sensor.gap(0, scene, 1, 2, q))

    def test_branch_keeps_prefix(self):
        args = 0, 1, 2, 'outward', 'inward'
        for t in (.25, .5, .625):
            gap, _ = r.branch(*args, t, .625)
            self.assertAlmostEqual(gap, r.sensor.gap(0, 'fixed', 1, 2) + .1*(2*t-1))
        with self.assertRaises(ValueError):
            r.branch(*args, .625, .5)
