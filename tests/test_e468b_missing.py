from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68B_value import missing as b


class MissingSupport(unittest.TestCase):
    def test_measured_old_support_can_be_outside_proposals(self):
        labels = np.full(34, 'FREE', dtype='<U7')
        labels[[0, 2]] = 'BLOCK'
        count = np.zeros((34, 3))
        count[0, 2] = 1
        ids = np.zeros((34, 1), int)
        y = b.native._proof(labels, count, np.ones_like(count, bool), ids, ids >= 0)
        self.assertFalse(y['proof'].any())
        np.testing.assert_array_equal(np.flatnonzero(y['witness']), [0])
        np.testing.assert_array_equal(np.flatnonzero((labels == 'BLOCK') & ~y['witness']), [2])

    def test_contrasts_and_rotation(self):
        mask = np.array([[True, False, True, True, True]])
        segment = np.eye(4)[[0, 2, 0, 1, 1]][None]
        pool, support = b.pooling(mask, segment, np.array([[1., 9., 3., 1., 1.]]))
        np.testing.assert_array_equal(support, [[4., 2., 0., 0.]])
        np.testing.assert_allclose(pool.sum(2), [[1., 0., 0., 0., 0.]])
        self.assertFalse(pool[..., 1].any())
        self.assertFalse(pool[:, 3:].any())
        ids = np.array([[4, 0, 3, 2, 1]])
        rotated = b.shifted(ids, mask)
        np.testing.assert_array_equal(rotated, [[2, 0, 1, 4, 3]])
        np.testing.assert_array_equal(ids, [[4, 0, 3, 2, 1]])
        self.assertEqual((pool @ ids[..., None])[0, 0, 0], (pool @ rotated[..., None])[0, 0, 0])

    def test_observation_boundary_and_address_binding(self):
        mask = np.array([[[True, True], [False, False]]])
        geo = np.zeros((1, 2, 2, 96))
        geo[0, 0, :, 16] = 1
        moves = np.array([[[1., 1.], [0., 0.]]])
        x = dict(keys=['003'], mask=mask, ids=np.array([[[4, 2], [-1, -1]]]),
                 index=np.array([[[2, 1], [0, 0]]]), geo=geo, moves=moves,
                 h=np.arange(12.).reshape(1, 3, 2, 2), width=mask.sum(2),
                 segment=np.eye(4)[[0, 1, 2, 3]].reshape(1, 2, 2, 4))
        panel = ({'003': {'slots': 1}}, {'003': {'sha': 'pin'}}, ['003'])
        rgb = np.zeros((390, 3))
        rgb[4] = 255
        with patch.object(b.native, '_panel', return_value=panel), \
                patch.object(b.native, '_fields', return_value=(rgb, moves[0])) as read:
            rows = b.features(Path('/dummy'), x, 'dev')
            read.assert_called_once_with(Path('/dummy/outputs')/b.native.GEOMETRY/'003.npz',
                                         'pin', ('R', 'moves'))
        np.testing.assert_array_equal(rows['B15'][0, :4], [6., 7., 2., 2.])
        np.testing.assert_array_equal(rows['B33_roll'][0, :4], [8., 9., -2., -2.])
        np.testing.assert_array_equal(rows['R'][0, :6], .5)
        self.assertEqual(len(rows['G']), 1)

    def test_weighting_and_dev_independence(self):
        use = np.array([[1, 0], [1, 1], [0, 1]], bool)
        w = b.weights(np.array([1, 1, 2]), use)
        np.testing.assert_allclose(w, [.25, .125, .125, .5])
        x = np.array([[0.], [1.], [1.], [2.]])
        train = {k: x for k in ('M', 'R', 'G', 'B15', 'B33')}
        dev = dict(train, B15_roll=x[::-1], B33_roll=x[::-1])
        first = b.kernels(train, dev, w)
        second = b.kernels(train, {k: z*1.e5+77 for k, z in dev.items()}, w)
        for name in b.ARMS+b.SHIFTS:
            np.testing.assert_array_equal(first[name][:4], second[name][:4])
        np.testing.assert_array_equal(first['GRH'][:4], first['GRH_roll'][:4])
        self.assertFalse(np.array_equal(first['GRH'][4:], first['GRH_roll'][4:]))

    def test_newton_with_repeated_queries_and_conflicting_labels(self):
        w = np.full(4, .25)
        k = 1.+np.kron(np.eye(2), np.ones((2, 2)))
        y = np.array([True, True, False, True])
        coef, trace = b.fit(k, y, w)
        p = b.sigmoid(k @ coef)
        self.assertGreater(p[0], p[2])
        self.assertLessEqual(np.abs(coef/4+w*(p-y)).max(), 1.e-10)
        self.assertTrue((np.diff([r['objective'] for r in trace]) <= 1.e-14).all())

    def test_budget_and_paired_denominators(self):
        risk = np.zeros((2, 34, 1))
        risk[:, 1] = np.nan
        top, ties = b.layer.schedule(risk)
        self.assertTrue(ties.all())
        self.assertFalse(top[:, 1].any())
        np.testing.assert_array_equal(top.sum(1), [[4], [4]])
        old = np.array([[1, 0], [0, 0], [1, 1]], bool)
        new = np.array([[0, 1], [0, 1], [0, 1]], bool)
        missing = np.array([[1, 1], [1, 1], [0, 0]], bool)
        diff = b.changes(new, old, missing, np.array([3, 4, 5]))
        self.assertEqual(diff['group_n_gain_loss'], [[2, 1, 1], [2, 1, 0]])
        self.assertEqual((diff['gain'], diff['loss'], diff['macro']), (2, 1, .25))
        self.assertEqual(diff['min_leave_one'], 0.)
