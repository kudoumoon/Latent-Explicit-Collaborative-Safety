"""Synthetic tests for C19-C. Do not open the development panels."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C19_validity import residual as r


def fixture(n=2):
    ids = np.stack([r.d.slate(k) for k in (90, 180)])
    old = np.zeros((n, 2, 9, 3), int)
    old[:, :, 4, -1] = 4
    visual = np.arange(n*18, dtype=float).reshape(n, 2, 9)
    return dict(ids=np.tile(ids, (n, 1, 1)), base=np.full((n, 2, 3), 'PASS', dtype='U7'),
                low=np.zeros_like(old), old=old, gap=np.where(old > 0, -.1, .3),
                H=visual, RGB=visual[..., ::-1].copy())


def plan(a):
    params = {}
    for name in r.FIT:
        n = r.design(a, name).shape[-1]
        for j, x in enumerate((np.zeros(n), np.ones(n), np.zeros(n+1))):
            params[f'{name}_{j}'] = x
    size = a['base'].shape
    return r.nominate(a, params, np.full(size, 2), np.zeros(size, bool))


class ResidualTest(unittest.TestCase):
    def test_no_longer_or_sibling_action_features(self):
        a = fixture()
        x = r.design(a, 'H')
        for k in ('old', 'gap', 'low'):
            a[k][..., -1] += 1
        a['H'][:, 1] += 3
        np.testing.assert_array_equal(x[:, 0, :, :2], r.design(a, 'H')[:, 0, :, :2])
        self.assertFalse(np.array_equal(x[:, 0], r.design(a, 'opposite_H')[:, 0]))
        swapped = {**a, 'H': a['H'][:, ::-1]}
        np.testing.assert_array_equal(r.design(a, 'opposite_H'), r.design(swapped, 'H'))
        np.testing.assert_array_equal(r.design(a, 'E'), r.design(swapped, 'E'))

    def test_selected_training_population_and_single_class_sensitivity(self):
        a = fixture()
        a['low'][0, 0, 2, 2] = 1
        counts = np.zeros_like(a['old'])
        counts[0, 0, :3, 2] = 1
        params, stats = r.train(a, counts)
        self.assertEqual(stats['used_tiles'], counts.size-1)
        self.assertEqual(stats['positive_tiles'], 2)
        self.assertEqual(stats['empty_fit'], 'unavailable_single_class')
        self.assertNotIn('empty_H_0', params)
        counts[1, 1, 3, 2] = 4
        params, stats = r.train(a, counts)
        self.assertEqual(stats['empty_positive_tiles'], 1)
        self.assertEqual(stats['empty_fit'], 'fitted')
        self.assertTrue(all(k+'_0' in params for k in r.SENSITIVITY))
        with self.assertRaisesRegex(ValueError, 'training population'):
            r.train(a, np.zeros_like(counts))

    def test_first_hit_without_action_change_and_uniform_expectation(self):
        a = fixture()
        a['base'][0, 1, -1] = 'REJECT'
        a['base'][1, 1, -1] = 'UNKNOWN'
        a['low'][1, 0, 1, -1] = 1
        q = plan(a)
        self.assertTrue((q['H'] == 0).all())
        self.assertTrue((q['anchor'] == 4).all())
        counts = np.zeros_like(a['old'])
        counts[:, :, 0, -1] = 2
        counts[0, 0, 4, -1] = 1
        hits, final = r.review(q, counts)
        self.assertEqual(hits['H'].sum(), 4)
        self.assertEqual((final['H'] != a['base']).sum(), 1)
        truth = np.where(counts.any(2), 'PENETRATION', 'CONTACT')
        stats = r.compare(q, hits, final, truth, np.array(['a', 'b']), 2)
        self.assertEqual(stats['scopes']['empty']['first']['H'], 3)
        self.assertEqual(stats['scopes']['empty']['uniform_fixed'], 2/9)
        self.assertEqual(stats['by_method']['H']['fixed'], 1)
        self.assertEqual(stats['by_method']['anchor']['H_vs_first']['gain'], 2)
        self.assertEqual(stats['intersection']['original_not_requested'], 1)
        truth[0, 0, -1] = 'CONTACT'
        with self.assertRaisesRegex(ValueError, 'contradicts truth'):
            r.compare(q, hits, final, truth, np.array(['a', 'b']), 2)

    def test_transfer_prefix_and_unseen_isolation(self):
        a = fixture(90)
        seen = np.tile([True]*5+[False], 18)
        a.update(seen=seen, all_base=np.full((108, 2, 3), 'PASS'),
                 i=np.flatnonzero(seen), prefix=np.arange(18)[:, None].repeat(6, 1))
        r.validate(a, 'C4')
        a['seen'][5] = True
        with self.assertRaisesRegex(ValueError, 'revisit'):
            r.validate(a, 'C4')
        a['seen'][5] = False
        a['gap'][3, 1, 0, 0] += .1
        with self.assertRaisesRegex(ValueError, 'prefix'):
            r.validate(a, 'C4')

    def test_opportunity_needs_all_conditions(self):
        x = np.eye(5, dtype=bool)
        stats = r.opportunity(~x[0], x[1], ~x[2], ~x[3], x[4])
        self.assertEqual(stats, dict(empty_pass_recoverable=2, no_old=1,
                                     original_not_requested=1, no_old_original_not_requested=0))

    def test_both_schedules_before_replies_both_decisions_before_labels(self):
        panels = {key: fixture(n*m) for key, (n, m) in r.LAYOUTS.items()}
        seen = np.tile([True]*5+[False], 18)
        panels['C4'].update(seen=seen, all_base=np.full((108, 2, 3), 'PASS'),
                            i=np.flatnonzero(seen), prefix=np.arange(18)[:, None].repeat(6, 1))
        receipt = dict(bank=r.PINS['bank'], c17a=r.PINS['C5'],
                       source=r.PANEL, weights=r.PINS['C4'])
        sealed = {}

        def load(folder, panel, name, fields):
            if panel == 'bank':
                a = panels['C5']
                return dict(ids=a['ids'], signature=np.repeat(np.arange(24), 7), counts=a['old'])
            a = panels[panel]
            if panel != 'C5':
                self.assertIn('weights', sealed)
            if name == 'replies':
                self.assertTrue({'C4_requests', 'C18_requests'} <= sealed.keys())
                return dict(counts=a['old'])
            if name == 'requests':
                return dict(H_rank=np.full(a['base'].shape, 4),
                            H_request=np.zeros(a['base'].shape, bool))
            self.assertEqual(name, 'observed')
            return a

        def evaluate(*args):
            self.assertTrue({'C4_decisions', 'C18_decisions'} <= sealed.keys())
            return {}, {}

        def seal(path, data):
            sealed[path.stem] = data
            return path.stem

        with (patch.object(r, 'check', return_value=receipt),
              patch.object(r, 'load', side_effect=load),
              patch.object(r.d, 'seal', side_effect=seal),
              patch.object(r, '_npz', side_effect=lambda path, pin, data: sealed[pin]),
              patch.object(r, 'evaluate', side_effect=evaluate),
              patch.object(r, 'dump', return_value='pinned') as dump):
            r.main(*(Path(k) for k in ('out', 'C5', 'bank', 'C4', 'C18')))
        self.assertEqual(dump.call_args.args[1]['summary'], 'pinned')

    def test_invalid_request_or_reply_stops(self):
        a = fixture()
        q = plan(a)
        q['request'][0, 0] = False
        with self.assertRaisesRegex(ValueError, 'review scope'):
            r.review(q, a['old'])
        a['old'][0, 0, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'physical counts'):
            r.review(plan(a), a['old'])


if __name__ == '__main__':
    unittest.main()
