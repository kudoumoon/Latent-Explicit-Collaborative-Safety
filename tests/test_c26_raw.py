import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C2_local.geometry import addresses
from experiments.E4_67C26_update import raw as r


class RawTest(unittest.TestCase):
    def test_native_rays_reproduce_c2_and_c24_masks(self):
        moves = np.tile([0., 1.], (34, 1))
        moves[1] = 0.
        moves[6:20, 0] = np.linspace(.1, .7, 14)
        moves[20:, 0] = -moves[6:20, 0]
        poses = np.eye(4)[None]
        poses[0, :3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
        k = np.array([[430., 0., 415.5], [0., 430., 239.5], [0., 0., 1.]])
        q, geo = r.rays(k, poses, moves)
        old, camera = addresses(k, poses, moves)
        np.testing.assert_array_equal(q.sum(2), old)
        np.testing.assert_array_equal(geo, camera)
        masks = r.masks(q)
        self.assertTrue(masks['all'][r.n.USE].all())
        self.assertFalse(masks['all'][1].any())
        np.testing.assert_array_equal(masks['legal'], old.any(2))
        sel = r.n.project(k, poses, moves)
        for i, row in enumerate(masks['top96']):
            np.testing.assert_array_equal(np.flatnonzero(row),
                                          np.sort(sel['ids'][i, sel['mask'][i]]))

    def test_subrays_distinguish_matched_reversed_mean(self):
        q = np.zeros((2, 1, 4, 2), bool)
        q[0, 0, 0, 1] = True
        c = np.zeros((1, 4, 3))
        c[0, 0, 1] = 16.
        c[0, :, -1] = [1, 2, 3, 4]
        np.testing.assert_array_equal(r.responses(q, c).ravel(), [6.5, 2.5])
        np.testing.assert_array_equal(r.responses(q, c[:, ::-1]).ravel(), [2.5, 2.5])
        mean = np.broadcast_to(c.mean(1, keepdims=True), c.shape)
        np.testing.assert_array_equal(r.responses(q, mean).ravel(), [3.5, 2.5])
        q[0, :, :, 1] = True
        np.testing.assert_array_equal(r.responses(q, c), r.responses(q, mean))

    def test_inverse_codes_include_unreachable_positives(self):
        q = np.zeros((3, 3, 4, 2), bool)
        q[1, 0, 2, 0] = True
        y = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=bool)
        got = r.codes(q, y)
        for j in range(3):
            x = np.column_stack((q[:, j].mean(1), np.ones(3)))
            exact = np.linalg.solve(x.T @ x+r.CODE_RIDGE*np.eye(3), x.T @ y[:, j])
            np.testing.assert_allclose(got[j], exact)
        self.assertGreater(got[1, -1], 0)
        self.assertFalse(got[2].any())

    def test_independent_layers_no_label_access_and_stable_rank(self):
        rng = np.random.default_rng(33)
        q = rng.random((34, 390, 4, 2)) < .3
        q[1] = False
        bank = {k: rng.normal(size=(390, 4, 6)) for k in r.LAYERS}
        geo = rng.normal(size=(390, 3))
        train = dict(group='a', target=rng.random((390, 3)), G=geo,
                     **{k: v.mean(1) for k, v in bank.items()})
        weights = r.fit([train])
        bank['G'] = geo
        values = r.fields(bank, q, weights)
        for name in r.POOLS:
            np.testing.assert_allclose(values['both_'+name],
                                       (values['B15_'+name]+values['B33_'+name])/2)
        for k in r.LAYERS:
            x = np.column_stack((np.ones(len(geo)), geo, train[k]))
            c = x @ weights[k]
            exact = np.einsum('atd,td->at', q.mean(2), c[:, :-1])+c[:, -1]
            np.testing.assert_allclose(values[k+'_mean'], exact)
        row = ('001', dict(group='g'), np.zeros((34, 2)), bank, q)
        with patch.object(r, 'panel', return_value=[row]), \
                patch.object(r.n, '_fields', side_effect=AssertionError('dev target access')):
            pred = r.predict(None, weights)
        self.assertEqual(len([k for k in pred if k.startswith('peak__')]), 39)
        self.assertTrue(np.isnan(pred['peak__legal__both_matched'][0, 1]))
        mask = np.broadcast_to(r.n.USE[:, None], (34, 6)).copy()
        mask[0, 2:] = False
        ids, peak = r.top_four(np.ones(mask.shape), mask)
        np.testing.assert_array_equal(ids[0], [0, 1, -1, -1])
        np.testing.assert_array_equal(ids[1], [-1]*4)
        self.assertTrue(np.isnan(peak[1]))
        np.testing.assert_array_equal(ids[2], np.arange(4))
