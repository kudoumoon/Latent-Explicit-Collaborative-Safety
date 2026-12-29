import unittest
import numpy as np

from experiments.E4_68C_future import measure, retention


class Measured(unittest.TestCase):
    def test_strict_order_and_coverage(self):
        x = np.zeros((168, 2, 3))
        ids = np.tile(np.arange(9), (168, 2, 1))
        truth = np.where(x == 1, 'PENETRATION', 'FREE')
        truth[2, 0, 1:] = 'PENETRATION'
        x[2, 0, 1:] = .75
        counts = np.zeros((*x.shape, 9))
        counts[2, 0, 1:, 1] = 2
        row = dict(risk=x, site=counts, q=counts/4)
        pairs = {'side': [((2, 0, 1), (2, 1, 1))]}
        result, _, _ = measure.metrics(row, truth, x >= 0, ids, counts, pairs)
        self.assertEqual(result['first_correct'], 1)
        self.assertEqual(result['side']['both'], 1)
        self.assertEqual(result['hit_permit'], 2)
        select = retention.proposals(row)
        self.assertEqual(select['joint'][2, 0, 0, 1], .375)
        self.assertEqual(select['onlyq'][2, 0, 0, 1], .5)
