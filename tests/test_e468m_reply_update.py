import unittest

import numpy as np

from experiments.E4_68M_relations import reply_update as ru


class ReplyUpdate(unittest.TestCase):
    def test_states(self):
        xyz = np.ones(5)
        z = np.array([[0, 1.1, 1.1, 1.1], [1, 2, .5, 1],
                      [.8]*4, [1.01]*4, [1.1]*4])
        self.assertEqual(ru.responses(z, xyz).tolist(), [0, 1, 2, 3, 4])

    def test_independent_protected_intervals(self):
        rows = np.zeros((4, 7), int)
        rows[:, 3] = [11, 11, 26, 17]
        state = np.array([[4, 3, 3], [3, 3, 3], [1, 4, 1], [2, 0, 2]])
        removed, confirmed, mixed = ru.reduce_segments(rows, state)
        self.assertEqual(removed.tolist(), [26])
        self.assertTrue(confirmed and mixed)
        self.assertEqual(ru.reduce_segments(rows, state, True)[0].tolist(), [])

    def test_unique_meter(self):
        q = np.array([[1, 25, 6, 6], [1, 25, 6, 5], [1, 25, 6, 5], [-1]*4])
        self.assertEqual(ru.cost(q, np.array([1, 2, 2, 0])), [4, 3, 1, 2, 1, 3, 2])
