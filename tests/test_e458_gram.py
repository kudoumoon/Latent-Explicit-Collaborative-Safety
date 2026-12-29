import unittest
import numpy as np
from experiments.E4_58_reader.gram import pair_features, sequence, DIM


class GramTests(unittest.TestCase):
    def test_no_common_term(self):
        x = np.arange(6*DIM).reshape(6, DIM)
        p, q = pair_features(np.stack((x+5, x-5)))
        np.testing.assert_array_equal(p, -x)
        np.testing.assert_array_equal(q, 5*np.ones_like(x))
        self.assertEqual(len(set(r[-1] for r in sequence())), 432)
