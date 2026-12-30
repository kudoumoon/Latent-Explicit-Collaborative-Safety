import unittest

import numpy as np

from experiments.E4_68I_convergence import ownership as o


class Ownership(unittest.TestCase):
    def test_partition_and_missing(self):
        ids = np.array([[9, 9, 2, 4, 9], [9, 1, 2, 3, 9], [9, 9, 2, 3, 9]])
        valid = np.ones_like(ids, bool)
        valid[0, 4] = False
        masks = o.partition(ids, 9, valid)
        np.testing.assert_array_equal(masks['always_active'], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(masks['switch_active'], [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(masks['never_active'], [0, 0, 1, 1, 0])
        np.testing.assert_array_equal(masks['any_id_switch'], [0, 1, 0, 1, 0])

    def test_removal_conserves_signed_changes_and_keeps_other_rays(self):
        ids = np.array([[9, 9, 2], [9, 1, 2], [9, 1, 2]])
        valid = np.ones_like(ids, bool)
        b = np.array([[0., -.1, .2], [.1, .1, .2]])
        c = np.array([[-.6, .1, 0.], [.1, -.1, 0.]])
        end = ids[-1] == 9
        hit = np.array([False, False, True])
        p = float(o.transfer(np.asarray(.6), c.sum()))
        result = o.contributions(b, c, o.partition(ids, 9, valid), end, hit, .6, p)
        self.assertAlmostEqual(result['without_always_active'], .6)
        self.assertAlmostEqual(result['without_switch_active'], p)
        self.assertAlmostEqual(result['negative_switch_active'], -.1)
        self.assertEqual(result['contributors'], 2)
        self.assertEqual(result['top_other_unchanged'], 1)
        self.assertTrue(result['unchanged_other_and_active_restores'])
        valid[0, 0] = False
        with self.assertRaises(ValueError):
            o.contributions(b, c, o.partition(ids, 9, valid), end, hit, .6, p)

    def test_component_bounds_and_owner_are_distinct(self):
        self.assertEqual(o.gap_state([.75, None]), 'FREE')
        self.assertEqual(o.gap_state([-.001, .001]), 'CONTACT')
        self.assertEqual(o.gap_state([-.002, -.001]), 'REVIEW')
        truth = dict(candidate_key='a', gap_m=[-.01, -.008], fixed_gap_m=[0., 0.],
                     active_gap_m=[-.01, -.008], labels=dict(lecs='BLOCK'))
        event = dict(candidate_key='a', first_touch_owner='static',
                     events=dict(penetration=dict(interval=[.4, .5], owner='active')))
        r = o.physical(truth, event, 'BLOCK')
        self.assertEqual((r['touch'], r['penetration']), ('static', 'active'))
        self.assertEqual((r['fixed'], r['active']), ('CONTACT', 'BLOCK'))
        event['candidate_key'] = 'b'
        with self.assertRaises(ValueError):
            o.physical(truth, event, 'BLOCK')
