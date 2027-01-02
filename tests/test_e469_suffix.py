import unittest
import numpy as np

from experiments.E4_69_system import suffix as s


class Suffix(unittest.TestCase):
    def test_axes(self):
        for a, scenario in [(-.02, 'approach'), (0., 'fixed'), (.02, 'depart')]:
            sim = s.Replay(np.full((108, 4), a))
            for q in (None, .72):
                self.assertAlmostEqual(sim.gap(2, 'draw', 0, 2, q),
                                       s.delayed_scene.gap(2, scenario, 0, 2, q), places=12)
            for t in (.4, .5, .8, 1.):
                cols = np.arange(120)
                np.testing.assert_allclose(sim.read(2, t, cols),
                                           s.delayed_scene.read(2, scenario, t, cols), atol=1e-12)

    def test_reverse(self):
        row = [.02, .02, -.02, -.02]
        self.assertAlmostEqual(s.displacement(row, 1.), .00125)
        self.assertAlmostEqual(s.displacement(row, .75), .000625)
        self.assertEqual(s.displacement(row, .5), 0.)

    def test_no_late_probe(self):
        rows = [{'q': .75}, {'q': .6, 'risk': dict(H=.5, E=.4, opposite_H=.3)}]
        arms = s.schedule(rows)
        self.assertTrue(all(x[0][0] != 'combo' for x in arms.values()))
        self.assertEqual(arms['H'][1], ['combo', 'arc'])
        self.assertEqual(arms['wrong'][1], ['recent', 'arc'])
