import unittest
from math import pi
from wms.sweep import sweep_distance, state, verify


class SweepTests(unittest.TestCase):
    def test_arc_both_directions(self):
        for sign in [-1, 1]:
            cmd = ([0, 0, .85], 0, pi, sign*pi, 1)
            self.assertAlmostEqual(sweep_distance(cmd, (1, sign-.1, sign+.1)), 0)
            self.assertAlmostEqual(sweep_distance(cmd, (0, sign-.1, sign+.1)), .9)

    def test_corner(self):
        cmd = ([0, 1.2, .85], 0, .8, 0, 1)
        self.assertEqual(verify('sweep', cmd, .25, [(1, -1, 1)]), 'FREE')
        self.assertEqual(verify('slab', cmd, .25, [(1, -1, 1)]), 'PENETRATION')

    def test_contact(self):
        self.assertEqual(state(-.001), 'CONTACT')
        self.assertEqual(state(.001), 'CONTACT')
        for m in ('sweep', '1m', '5cm', 'slab'):
            self.assertEqual(verify(m, ([0, 0, .85], 0, .75, 0, 1), .25,
                                    [(1, -1, 1)]), 'CONTACT')
