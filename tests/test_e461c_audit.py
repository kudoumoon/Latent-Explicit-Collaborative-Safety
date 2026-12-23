import unittest
import numpy as np
from experiments.E4_61C_audit import environment as e


class Panel(unittest.TestCase):
    def test_factorial_labels(self):
        self.assertEqual(len(set(e.schedule())), 1764)
        for first in [(.32, 1.1), (.4, .8), (.6, .52)]:
            w = e.scene.make(first, (.008, .04), "occlusion", angle=26)
            expected = "FREE" if first[0] > .4 else "CONTACT" if first[0] == .4 else "PENETRATION"
            self.assertEqual(e.independent_truth(w, 0, .4, first), expected)

    def test_phase(self):
        a = np.zeros((12, 80, 4), dtype=[("point", "<f8", 3), ("row", "u1")])
        a["point"][..., 0] = np.arange(80)[None, :, None]
        p, ids = e.rotating(a)
        self.assertEqual(len(p), 240)
        self.assertEqual(len(set(p[:80, 0])), 80)
        self.assertTrue(np.all(ids//100 == np.arange(240)//80))
