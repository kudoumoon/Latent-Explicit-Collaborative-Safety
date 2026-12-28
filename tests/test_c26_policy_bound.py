import io
import unittest

import numpy as np

from experiments.E4_67C26_update import policy_bound as b


class BoundsTest(unittest.TestCase):
    def test_prefix_vs_minimum(self):
        bits = np.array([[1, 0], [1, 0], [1, 1], [0, 1]], bool)
        prices, optimum, angular, bad, _ = b.proposals(bits, np.arange(4))
        self.assertEqual(prices, [3, 1])
        self.assertEqual(len(bad), 0)
        arms = b.select(2, prices[0], optimum, angular)
        np.testing.assert_array_equal(arms['plan'], [0, 1])
        for tag in ('prefix', 'gated'):
            self.assertFalse(len(arms[tag]))
        for tag in ('minimum', 'interval'):
            np.testing.assert_array_equal(arms[tag], [2])

    def test_noninterval_fails_independently(self):
        bits = np.array([[1, 0], [0, 1], [1, 0]], bool)
        prices, optimum, angular, bad, _ = b.proposals(bits, np.arange(3))
        self.assertEqual(prices, [2, 2])
        self.assertEqual(len(optimum), 2)
        self.assertEqual(len(angular), 0)
        np.testing.assert_array_equal(bad, [0])
        selected, valid = b.interval_cover(bits, np.array([0, 2, 1]))
        self.assertEqual(len(valid), 0)
        self.assertTrue(bits[selected].any(0).all())

    def test_impossible_and_empty(self):
        for m in (0, 1):
            prices, optimum, angular, bad, _ = b.proposals(np.zeros((4, m), bool), np.arange(4))
            self.assertEqual(prices, [-m, -m])
            self.assertEqual(len(bad), 0)
            arms = b.select(2, prices[0], optimum, angular)
            self.assertEqual(len(arms['minimum']), 1-m)
            self.assertEqual(len(arms['prefix']), 1-m)
            self.assertEqual(len(arms['gated']), 2*(1-m))

    def test_lost_rejection_on_stop(self):
        before = np.array(['PASS', 'UNKNOWN', 'REJECT'])
        after = np.array(['UNKNOWN', 'PASS', 'UNKNOWN'])
        result = b.paired(before, after, np.array([True, True, False]))
        self.assertEqual(result['pass_lost'], 1)
        self.assertEqual(result['pass_gained'], 1)
        self.assertEqual(result['reject_lost_stopping'], 1)
        with self.assertRaisesRegex(ValueError, 'unpaid verdict'):
            b.paired(before, after, np.zeros(3, bool))

    def test_selected_only_and_duplicate_charges(self):
        buf = io.BytesIO()
        values = np.full((2, 64, 3), np.nan)
        values[1, (1, 4)] = [[1., 1., 1.], [2., 2., 2.]]
        np.save(buf, values)
        buf.seek(0)
        slots = np.array([[-1, -1, -1], [4, 1, -1]])
        output = list(b.read_selected(buf, slots))
        self.assertEqual(output[0][1].shape, (0, 3))
        np.testing.assert_array_equal(output[1][1], values[1, (1, 4)])
        buf.seek(0)
        slots[1, 2] = 1
        with self.assertRaisesRegex(ValueError, 'duplicate charge'):
            list(b.read_selected(buf, slots))


if __name__ == '__main__':
    unittest.main()
