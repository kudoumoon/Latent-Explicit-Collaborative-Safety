import unittest
from unittest.mock import patch

import numpy as np

from wms import smb, smb_counterfactual as cf
from wms.smb_evaluation import _ordered, _cf_record
from experiments.E4_67_SafeMoveBench.verify import support


def payload(n=49):
    return dict(rgb=np.zeros((n, 4, 6, 3), dtype=np.uint8),
                t_s=np.arange(n)/24, K_rgb=np.diag([2., 2., 1.]),
                camera_cv=np.tile(np.eye(4), (n, 1, 1)),
                actions_m=np.column_stack((np.zeros((34, 2)), 1-np.arange(34))))


class SafeMoveBenchTest(unittest.TestCase):
    def test_denied_splits_without_io(self):
        for bad in (None, 'test', 'external', 'challenge', '*', ''):
            with self.assertRaises(ValueError):
                smb.Development('.', split=bad)

    def test_channels(self):
        for name in ('id', 'keep', 'arm', 'protocol', 'future', 'valid', 'depth_m', 'query_index'):
            with self.assertRaises(ValueError):
                smb.checked(dict(payload(), **{name: np.array(0)}), 'counterfactual', False)
        x = payload()
        x['t_s'][4] += .01
        with self.assertRaises(ValueError):
            smb.checked(x, 'diverse', False)

    def test_proposed_and_observed(self):
        for name, m in [('counterfactual', 121), ('diverse', 13)]:
            x = smb.checked(payload(), name, False)
            self.assertEqual(x['query_index'], 48)
            self.assertEqual(len(x['t_s']), 49)
            self.assertEqual(x['request_cv'].shape, (34, m, 4, 4))
            self.assertTrue(np.array_equal(x['request_cv'][:, -1, :3, 3], x['actions_m']))
            self.assertFalse(x['camera_cv'].flags.writeable)
            self.assertEqual('request_s' in x, name == 'counterfactual')
        x = payload(3)
        a = x.pop('actions_m')[0]
        plan = smb.paths(a[None], 5)
        plan[0, 1, 0, 3] = .1
        x.update(command_m=a, request_cv=plan, request_index=np.arange(5),
                 query_index=np.array(2))
        self.assertEqual(smb.checked(x, 'main', False)['request_cv'][0, 1, 0, 3], .1)

    def test_unknown_route(self):
        dev = object.__new__(smb.Development)
        dev.split = 'train'
        dev._rows = {'x': dict(protocol='counterfactual', split='train')}
        with self.assertRaises(ValueError):
            dev.read('diverse', 'x', depth=True)
        with self.assertRaises(ValueError):
            dev.read('counterfactual', 'unlisted', depth=False)
        with patch.object(cf, 'catalog', return_value=[]):
            with self.assertRaises(ValueError):
                cf.load(None, dict(split='train', protocol='counterfactual'), depth=False)

    def test_reference_order_and_band(self):
        uid = 'CF0001'
        perm = cf.action_order(uid)
        self.assertEqual(sorted(perm), list(range(34)))
        self.assertEqual(perm[:2], [0, 1])
        r = dict(served_action='3', raw_action=str(perm[3]), lo='-.002', hi='0',
                 static_safe='1', status='CONTACT')
        self.assertFalse(_cf_record(r, uid)['inside_contact_band'])
        with self.assertRaises(ValueError):
            _cf_record(dict(r, raw_action='0'), uid)
        with self.assertRaises(ValueError):
            _ordered({0: r, 2: r}, 2)

    def test_interaction_support(self):
        uid = 'CF0001'
        history = [[dict(status='FREE', static_safe=True) for _ in range(34)]
                   for _ in range(3)]
        history[0][0]['status'] = 'BLOCK'
        self.assertEqual(support(uid, history)['same_length_pairs'], 2)
        for k in range(29, 34):
            j = cf.action_order(uid).index(k)
            history[1][j]['status'] = 'BLOCK'
            history[2][j]['status'] = 'CONTACT'
        self.assertEqual(support(uid, history)['reverse_pairs'], 1)
        self.assertEqual(support(uid, history)['same_length_pairs'], 0)
        history[1][0]['static_safe'] = False
        with self.assertRaises(ValueError):
            support(uid, history)

    def test_query_isolation(self):
        x = smb.checked(payload(), 'counterfactual', False)
        y = smb.single_action(x, 2)
        self.assertNotIn('actions_m', y)
        self.assertFalse(np.shares_memory(y['request_cv'], x['request_cv']))
        self.assertFalse(np.shares_memory(y['command_m'], x['actions_m']))
        self.assertTrue(np.array_equal(y['request_cv'][0], x['request_cv'][2]))
        self.assertTrue(np.array_equal(y['command_m'], x['actions_m'][2]))
        for bad in (-1, 34, True):
            with self.assertRaises(ValueError):
                smb.single_action(x, bad)

    def test_native_order(self):
        uid = 'CF0020'
        angles = np.radians([-45, -30, -20, -10, 0, 10, 20, 30, 45])
        rays = np.stack([np.sin(angles), np.zeros(9), np.cos(angles)], axis=1)
        bank = np.vstack(([0., 0., 1.], np.zeros(3), rays*.25, rays*.5, rays*.75,
                          rays[[0, 1, 2, 3, 5]]))[cf.action_order(uid)]*.7
        cf.verified_bank(uid, bank)
        bank[[2, 3]] = bank[[3, 2]]
        with self.assertRaises(ValueError):
            cf.verified_bank(uid, bank)
