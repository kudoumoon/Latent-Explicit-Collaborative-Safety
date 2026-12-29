import unittest

import numpy as np

from experiments.E4_67C19_validity import bridge as b


class BridgeTest(unittest.TestCase):
    def test_mask(self):
        a, c = b.visibility(0), b.visibility(3)
        np.testing.assert_array_equal(a[:, :, ::-1], c)
        self.assertTrue(a[:5].all() and a[12].all())
        self.assertEqual(int(a[5:12].sum()), 7*60*20)

    def test_validity(self):
        world, _ = b.setup(0)
        dep = np.full((13, 60, 80), 2.)
        mask = b.visibility(0)
        a = b.observe(dep, world.poses, world.axes, mask)
        dep[~mask] = .5
        self.assertEqual(a, b.observe(dep, world.poses, world.axes, mask))

    def test_layouts(self):
        for g in range(12):
            w, travel = b.setup(g)
            self.assertGreaterEqual(float(w.radii.min()), .008)
            for event in b.panel.EVENTS:
                frames, gap = b.panel.preflight(w, event, travel)
                self.assertGreater(gap, 0)
                self.assertEqual(len(frames), 13)
