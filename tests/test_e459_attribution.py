import unittest
import numpy as np
from experiments.E4_59_recheck.attribution import features


class Supplement(unittest.TestCase):
    def test_binding(self):
        x = {m: np.full((6, 300, n), 1.) for m, n in [("g", 8), ("w", 1), ("pair", 4), ("shifted", 4)]}
        x["shifted"][:, :, 2:] = 7.
        x["pair"][3:] = 9.
        ix = np.arange(6)[::-1]
        self.assertTrue((features(x, "minus", ix)[:, :, 9:11] == 7).all())
        self.assertTrue((features(x, "plus", ix)[:, :, 9:11] == 1).all())
        self.assertTrue((features(x, "xxWP", ix)[:3, :, 9:] == 9).all())
        for m in ("native", "diff", "WR", "WP", "WS", "rollWP"):
            self.assertFalse(features(x, m, ix)[:, :, 1:9].any())
