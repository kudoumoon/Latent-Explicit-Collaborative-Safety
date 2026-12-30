import unittest
import numpy as np
from experiments.E4_68M_relations.partition import design


class Partition(unittest.TestCase):
    def setUp(self):
        component = np.r_[np.arange(8), np.arange(4), np.arange(8, 16)]
        self.g = dict(component=component, parent=component, asset=component.copy(),
                      group=np.arange(20), family=np.r_[np.full(8, 3), np.full(12, 2)])

    def test_all_doses_exclude_test(self):
        fold, linked, rows = design(self.g)
        self.assertEqual(linked.sum(), 12)
        for k, row in enumerate(rows):
            test = row['test_core'] | row['test_linked'] | row['test_remote']
            np.testing.assert_array_equal(test, fold == k)
            np.testing.assert_array_equal(~test, row['all'])
            self.assertFalse(row['remote'][8:12].any())
            self.assertFalse(row['core'][8:].any())
            self.assertFalse(set(self.g['asset'][test]) & set(self.g['asset'][row['all']]))

    def test_crossing_asset_is_rejected(self):
        self.g['asset'][:] = 0
        with self.assertRaisesRegex(ValueError, 'overlap asset'):
            design(self.g)
