import unittest
import numpy as np


class Scale(unittest.TestCase):
    def test_parent_partition(self):
        from experiments.E4_68M_relations.scale import fold_train
        parts = [fold_train(i) for i in range(4)]
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(39))
        for i, rows in enumerate(parts):
            self.assertTrue(np.all(rows//3 % 4 == i))
            self.assertIn(len(rows), (9, 12))
