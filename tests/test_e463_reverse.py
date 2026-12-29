import unittest
import numpy as np

from experiments.E4_63_reverse.prepare import reverse
from experiments.E4_61_exchange.scene import make


class ReverseTests(unittest.TestCase):
    def test_path(self):
        for view in ("turn", "occlusion", "missing"):
            cfg = 30, 1.65, (.008, .04), view, (.32, .72)
            r = reverse(cfg)
            old = make(cfg[4], cfg[2], view, cfg[0], cfg[1])
            for key in ("radii", "centers", "axes"):
                np.testing.assert_array_equal(getattr(r, key), getattr(old, key))
            self.assertEqual(r.poses[[0, 4, 12]].tobytes(), old.poses[[0, 4, 12]].tobytes())
            self.assertEqual(r.poses.tobytes() == old.poses.tobytes(), view == "missing")
            if view != "missing":
                self.assertAlmostEqual(r.poses[8, 0, 2], -1.)
                self.assertAlmostEqual(old.poses[8, 0, 2], 1.)

    def test_mirror_projection(self):
        from experiments.E4_61_exchange.scene import _render
        a = reverse((26, 1.25, (.008, .04), "turn", (.32, .72)))
        b = make((.72, .32), (.04, .008), "turn", 26, 1.25)
        for t in range(13):
            _, l, _ = _render(a, t, 80, 60)
            _, r, _ = _render(b, t, 80, 60)
            np.testing.assert_allclose(l, r[:, ::-1], atol=1.e-10, rtol=0)
