import unittest
import numpy as np

from experiments.E4_67C14_relations import binding as b


class BindingTest(unittest.TestCase):
    def test_permutation_exposes_binding(self):
        s = np.broadcast_to(np.arange(144.), (2, 34, 144))
        proof = s == 143
        ref = b.link.pool(s, np.ones((2, 144), bool))
        self.assertTrue((b.outcomes.first_hit(s, proof) == 1).all())
        for k in range(1, 12):
            m = b.rotate(s, k)
            self.assertTrue((m[..., 0] < 12).all())
            self.assertTrue((b.outcomes.first_hit(m, proof) > 1).all())
            self.assertTrue((b.outcomes.first_hit(m, b.rotate(proof, k)) == 1).all())
            self.assertEqual(ref.tobytes(), b.link.pool(m, np.ones((2, 144), bool)).tobytes())
            np.testing.assert_array_equal(b.rotate(m, -k), s)

    def test_same_total_different_candidates(self):
        t = np.array([[[0, 1, 2]], [[0, 2, 1]]])
        out = b.describe(t, np.ones((1, 3), bool), np.zeros((1, 3), int), np.array([0]), 1)
        self.assertEqual(out['any_change']['hits'], 2)
        self.assertEqual(out['offsets'][1]['gained'], 1)
        self.assertEqual(out['offsets'][1]['lost'], 1)
        self.assertEqual(out['offsets'][1]['hits'], 1)
