import unittest

import numpy as np
from experiments.E4_67C17_intent import mechanism as m, support


class CoverageTest(unittest.TestCase):
    def test_do_not_replace_witness(self):
        base = np.array(['PASS', 'PASS', 'PASS', 'UNKNOWN', 'REJECT'])
        orig = np.array([True, False, False, False, False])
        old = np.array([0, 0, 0, 0, 4, 1, 0, 0, 0])
        q, k = support.refresh(base, orig, np.full(5, 4), np.array([0, 0, 5, 0, 0]), old)
        self.assertEqual(q.tolist(), [True, True, False, False, False])
        self.assertEqual(k.tolist(), [4, 0, 4, 4, 4])

    def test_registered_old_support(self):
        ids = m.d.slate(112)
        lead = m.Lead((.4, 0.), .1, False, 4, 112, 8, int(ids[0]), tuple(ids),
                      False, False, False, False, int(ids[3]), True)
        old = np.zeros(9, int)
        old[4] = 10
        self.assertEqual(support.propose(lead, 'PASS', old, ids), int(ids[3]))
        old[3] = 1
        self.assertIsNone(support.propose(lead, 'PASS', old, ids))
        with self.assertRaises(ValueError):
            support.propose(lead, 'PASS', old[:-1], ids)
