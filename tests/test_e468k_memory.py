import json
import unittest

import numpy as np

from experiments.E4_68K_relations import memory as m


class Selection(unittest.TestCase):
    def test_redundant_nominations_and_exact_pair(self):
        votes = np.array([[0, 1, 2, 3], [0, 1, 2, 3], [4, 5, 6, 7]])
        total, pair = m._select(votes, False)
        np.testing.assert_array_equal(total[pair], [0, 1])
        written, pair = m._select(votes, True)
        np.testing.assert_array_equal(written[pair], [0, 4])
        # Address zero is the greedy winner, but both distinct first choices fit.
        written, pair = m._select(np.array([[1, 0, 3, 4], [2, 0, 3, 4]]), True)
        np.testing.assert_array_equal(written, [0, 1, 2, 3])
        np.testing.assert_array_equal(written[pair], [1, 2])

    def test_permutation_and_excluded_action_do_not_change_selected_records(self):
        obs = np.arange(1, 49, dtype=np.float32).reshape(1, 12, 4)
        ids = np.array([[[7, 5, 4, 6], [1, 0, 2, 3], [3, 0, 2, 1]]])
        alt = ids.copy()
        alt[0, 0] = [8, 9, 10, 11]
        order = [2, 0, 1]
        obs.flags.writeable = ids.flags.writeable = False
        for cover in (False, True):
            a = m._store(ids, obs, cover)
            b = m._store(alt, obs, cover)
            c = m._store(ids[:, order], obs, cover)
            for key in a:
                np.testing.assert_array_equal(a[key][:, 0], b[key][:, 0])
                np.testing.assert_array_equal(a[key][:, order], c[key])
            self.assertFalse(np.shares_memory(a['keep_data'], a['write_data']))
            self.assertFalse(np.shares_memory(a['keep_data'], obs))


class CentreReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n, d = m.score.SHAPE
        grid = m.score.GRID
        depth = np.zeros((49, *grid), dtype=np.float32)
        depth[0, 0, :4] = 1.
        depth[48, 0, 0] = 2.
        z = np.broadcast_to(depth, (n, *depth.shape))
        pose = np.tile(np.eye(4), (n, 49, 1, 1))
        pose[:, 0, 0, 3] = .5
        k = np.array([[12., 0., 6.], [0., 12., 6.], [0., 0., 1.]])
        action = np.zeros((n, d, 3))
        action[:, 1:, 2] = 2.
        cls.public = dict(z=z, valid=z > 0, pose=pose, k=np.tile(k, (n, 1, 1)), action=action)
        scores = np.zeros((len(m.TAPS), *grid), np.float32)
        scores[0, 0, :5] = [4., 3., 2., 1., 10.]
        cls.site = np.broadcast_to(scores, (n, d, *scores.shape))
        cls.saved = m.plan(cls.site, cls.public)

    def test_observed_centres_times_and_byte_budget(self):
        saved = self.saved
        np.testing.assert_array_equal(saved['direct'][0, 0], [4, 0, 1, 2])
        np.testing.assert_array_equal(saved['valid'][0, 0], [0, 1, 2, 3])
        self.assertEqual(saved['nearest'][0, 1, 0], 4*m.score.SIZE)
        self.assertEqual(saved['nearest'][0, 0, 0], 0)
        np.testing.assert_array_equal(saved['cover_keep_data'][0, 0],
                                      [[1., .5, 0., 1.], [1., 1.5, 0., 1.]])
        np.testing.assert_array_equal(saved['cover_evict'][0, 0], [2, 3])
        for policy in m.POLICIES:
            for stage, size in [('write', 72), ('keep', 36)]:
                stem = policy+'_'+stage
                self.assertEqual(sum(saved[stem+key][0, 0].nbytes for key in ('', '_data')), size)

    def test_missing_depth_fails_instead_of_writing_a_zero(self):
        z = self.public['z'].copy()
        z[0, 0, 0, :2] = 0.
        with self.assertRaisesRegex(ValueError, 'centre depths'):
            m._centres(dict(self.public, z=z, valid=z > 0))

    def test_separate_proxies_original_parent_and_eviction_accounting(self):
        shape = m.score.SHAPE
        proxy = np.zeros((*shape, len(m.TAPS), m.score.SIZE), bool)
        proxy[0, 0, 0, 3] = proxy[1, 0, 0, 0] = proxy[3, 1, 0, 1] = True
        center = np.zeros_like(proxy)
        center[1, 0, 0, 0] = True
        kind = np.zeros(shape, np.int8)
        kind[0, 0], kind[1, 0], kind[3, 1] = 1, 2, 1
        y = kind > 0
        y[4, 1] = True
        truth = dict(y=y, kind=kind, proxy=proxy, center=center)
        result = m.evaluate(self.saved, truth, kind == 1)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['missing_patch']['n'], 1)
        patch = result['patch']
        self.assertEqual(patch['location']['direct']['four']['hit']['n'], 2)
        self.assertEqual(patch['location']['valid']['four']['hit']['n'], 3)
        table = patch['storage']['cover']
        self.assertEqual(table['evicted_last']['n'], 1)
        self.assertEqual(table['keep']['active_joint']['n'], 1)
        self.assertEqual(table['keep']['hit']['original'], 1)
        self.assertEqual(table['keep']['hit']['parents'][:2], [1, 1])
        self.assertEqual(result['center']['storage']['cover']['keep']['hit']['n'], 1)
        wrong = self.saved['cover_keep_data'].copy()
        wrong[0, 0, 0, 1] += 1.
        with self.assertRaisesRegex(ValueError, 'retained observation'):
            m.evaluate(dict(self.saved, cover_keep_data=wrong), truth, y)


if __name__ == '__main__':
    unittest.main()
