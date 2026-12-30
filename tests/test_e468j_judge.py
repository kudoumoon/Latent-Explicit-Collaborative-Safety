import unittest

import numpy as np

from experiments.E4_68J_evidence.judge import compose


class Transfer(unittest.TestCase):
    def test_keep_original_protection(self):
        p = np.array([[.51, .49, .51]])
        g4 = {s: (None, {'native': (p, p >= .5)}) for s in ('6801', '6802', '6803', 'mean')}
        result = compose(g4, -np.ones_like(p), np.zeros((3, 1, 3)), np.array([[True, True, False]]))
        self.assertTrue((result[-1][0] < .5).all())
        np.testing.assert_equal(result[-1][1], [[True, False, False]])
