import unittest

from experiments.E4_69_system.lineage import braking_ids, trace


class Lineage(unittest.TestCase):
    def test_same_fold_is_not_direct_access(self):
        links = trace(dict(a='1', b='1', c='2'), dict(fit={'b'}, screen={'b'}))
        self.assertEqual(links['a'], ([], ['fit', 'screen']))
        self.assertEqual(links['c'], ([], []))

    def test_scene_and_id_required(self):
        rows = {'P1-x': dict(direction='P1', source_id='x', source='H', scene='1')}
        t = dict(sample='x', tier='A', mother='H/1', independent_test='False')
        r = dict(sample='x', tier='A', independent_test=False, checked_cells=4,
                 purpose='internal_braking_audit')
        self.assertEqual(braking_ids(rows, [t], [r]), {'P1-x'})
        for bad in [dict(t, mother='H/2'), dict(t, independent_test='True')]:
            with self.assertRaises(ValueError):
                braking_ids(rows, [bad], [r])
        with self.assertRaises(ValueError):
            braking_ids(rows, [t], [r, r])
