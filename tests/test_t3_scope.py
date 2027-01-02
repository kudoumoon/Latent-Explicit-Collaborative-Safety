import unittest
import numpy as np

from wms.review_scope import physical_scope, nominate, authorize_update


class ReviewScope(unittest.TestCase):
    def test_priority(self):
        c = np.zeros((9, 3), dtype=int)
        c[3] = (0, 1, 5)
        c[7] = (0, 1, 1)
        c[8] = (0, 0, 100)
        scope = physical_scope('r', list(range(9)), c, np.array([True, True, False]))
        self.assertEqual(scope.admissible, (3, 7))
        self.assertEqual(nominate(scope, np.arange(9)), 7)
        yes = np.ones(3, dtype=bool)
        hit = np.array([False, True, True])
        self.assertEqual(authorize_update(scope, 'r', 7, hit, yes).tolist(), [False, True, False])
        self.assertFalse(authorize_update(scope, 'r', 7, hit, ~yes).any())
        for key, tile in [('r', 8), ('different', 7)]:
            with self.assertRaises(ValueError):
                authorize_update(scope, key, tile, hit, yes)

