import unittest
import numpy as np
from experiments.E4_67C25_response.stopping import signals


class Choices(unittest.TestCase):
    def test_no_unpaid_query(self):
        v = np.ones(4)
        states = np.array(['CHECKED_MISS', 'LOCAL_REFUTATION', 'UNKNOWN', 'PROVED'])
        out = signals(states, v, v*.3, v*.8)
        self.assertTrue(all(not take[2:].any() for take in out.values()))
        self.assertEqual(out['both'].tolist(), [False, True, False, False])
        self.assertEqual(out['proof'].sum(), 2)
        self.assertEqual(out['joint'].sum(), 0)
        self.assertEqual(out['intact'].sum(), 1)

    def test_bad_input(self):
        v = np.ones(1)
        with self.assertRaises(ValueError):
            signals(np.array(['BAD']), v, v, v)
