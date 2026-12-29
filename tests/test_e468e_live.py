import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68E_foresight import live
from wms.review_certificate import Raster


class TestLive(unittest.TestCase):
    def test_tiles_keep_raw_subcells_and_slot_order(self):
        state = torch.arange(4*30*52).reshape(4, 30, 52, 1).bfloat16().expand(-1, -1, -1, 2048)
        ids = np.array([live.seg.d.slate(k) for k in (80, 208+12)])
        raw = live.tiles(state, ids)
        self.assertEqual(raw.shape, (2, 9, 4, 2, 2048))
        self.assertEqual(raw.dtype, torch.bfloat16)
        for s, k in np.ndindex(ids.shape):
            y, x = divmod(ids[s, k], 26)
            explicit = state[1:3, 2*y:2*y+2, 2*x:2*x+2, 0].reshape(2, 4).T
            self.assertTrue(torch.equal(raw[s, k, ..., 0], explicit))
        ids[0] = ids[0, ::-1]
        with self.assertRaises(ValueError):
            live.tiles(state, ids)

    def test_sparse_exclusion_only_uses_purchased_columns(self):
        theta = live.d.THETA
        pool = np.arange(0, 832, 2)[::-1]
        grid = np.array([[0., 1.], [.1, 1.], [.2, 1.], [0., .002]])
        raster = Raster.build(grid, theta, .007)
        active = np.array([True, False, True, True])
        need = live.required_ranges(raster, active, pool)
        for k in live.BUDGETS:
            idx = np.argsort(abs(theta[pool]))[:k]
            ranges = np.zeros(832)
            ranges[pool[idx]] = np.linspace(.4, 1.2, k)
            excluded = (ranges[pool[idx], None] > need[idx]).any(0)
            np.testing.assert_array_equal(excluded, ~raster.possible(ranges)[active])
        with self.assertRaises(ValueError):
            live.required_ranges(raster, active, np.zeros(416, int))

    def test_rankings_nested_and_depth_blind(self):
        pool = np.arange(0, 832, 2)
        theta = live.d.THETA[pool]
        angle = theta[100]
        targets = angle+np.array([.01, 0., -.01])
        ideal = np.zeros((416, 5), bool)
        ideal[23, :3] = True
        ideal[17, 2:] = True
        ranks = live.rankings(theta, angle, targets, ideal)
        self.assertEqual(tuple(ranks)+('stab',), live.TAGS)
        self.assertEqual(ranks['near'][0], 100)
        self.assertEqual(ranks['mixed'][0], abs(targets[0]-theta).argmin())
        self.assertEqual(set(ranks['cover'][:2]), {23, 17})
        self.assertTrue((theta[ranks['left']] < angle).all())
        self.assertTrue((theta[ranks['right']] > angle).all())
        for seq in ranks.values():
            self.assertEqual(len(np.unique(seq)), max(live.BUDGETS))
        old = live.d.subsets(pool, angle)
        for tag in ('near', 'spread'):
            np.testing.assert_array_equal(ranks[tag][:16], old[tag+'16'])

    def test_stab_uses_pool_and_buys_core_only_when_complete(self):
        theta = np.array([.5, .4, .3, .2, .1])
        ideal = np.array([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 1]], bool).T
        near = np.array([0, 1, 2, 3, 4])
        np.testing.assert_array_equal(live.stabbing(theta, ideal, near, 1), [0])
        np.testing.assert_array_equal(live.stabbing(theta, ideal, near, 2), [3, 1])
        np.testing.assert_array_equal(live.stabbing(theta, ideal, near, 3), [3, 1, 0])
        ideal[:, 2] = False
        np.testing.assert_array_equal(live.stabbing(theta, ideal, near, 2), [0, 1])

    def test_padded_requests_and_geometry_align(self):
        pool = np.arange(0, 832, 2)
        cols = np.array([200, 201])
        theta = live.d.THETA[cols]
        xy = live.d.CAMERA+np.column_stack((np.sin(theta), np.cos(theta)))
        info = dict(nearest_col=200, decision=.625, acquired=.5, old_points=1,
                    nearest_depth=1., arrival=.9, length=.6, bound_margin=.02,
                    old_margin=-.01, reachable=2, needed=3)
        raster = Raster.build(np.array([[0., 1.], [.1, 1.]]), live.d.THETA, .012)
        job = (info, np.array([0., 1.]), cols, xy, np.array([True, False]),
               np.ones(2, bool), live.d.subsets(pool, theta[0]))
        plan = dict(columns=pool[None], rows=np.array([[0, 0, 1]]))
        with patch.object(live.d, 'contracts', return_value=[job]), \
                patch.object(live.seg.b, 'incidence', return_value=raster):
            _, selected, x = live.requests(None, plan, None, {})
        self.assertEqual(x['geometry'].shape, (1, len(live.MODES), len(live.FEATURES)))
        self.assertTrue(np.isfinite(x['geometry']).all())
        for m, k in enumerate(live.COST):
            np.testing.assert_array_equal(x['columns'][0, m, :k], pool[selected[0, m, :k]])
            self.assertTrue((x['columns'][0, m, k:] == -1).all())
            self.assertTrue((x['angles'][0, m, k:] == 0).all())

    def test_replay_separates_counterfactuals_and_fee(self):
        k = max(live.BUDGETS)
        pool = np.arange(0, 832, 2)
        selected = np.where(np.arange(k) < live.COST[:, None], np.arange(k), -1)[None]
        x = dict(columns=pool[selected], pool=pool[None])
        bank = np.ones((3, 1, 416))
        bank[1, 0, 250] = 2.
        bank[2, 0, 3] = 3.

        def measure(job, cols, depth):
            self.assertEqual(len(depth), len(cols))
            return dict(total=depth.sum(), cost=len(depth))

        with patch.object(live.d, 'predict', side_effect=measure):
            records, paid = live.replay([None], selected, x, bank)
        np.testing.assert_array_equal(paid[0], paid[1])
        self.assertEqual(paid[2, 0, 0].sum(), 1.)
        for row in records:
            if row['mode'] == 'all416':
                self.assertEqual(row['cost'], 416)
            else:
                self.assertEqual(row['cost'], live.COST[live.MODES.index(row['mode'])])

    def test_counterfactual_branches_remain_when_all_speeds_separable(self):
        paid = np.array([[[[1.], [1.]]], [[[1.], [2.]]], [[[2.], [3.]]]])
        gap = np.array([[-.03], [0.], [.02]])
        branches = np.array([[[-.03, 0., .02]], [[-.03, 0., .02]], [[.01, .02, .02]]])
        y = live.alternatives(paid, gap, branches)
        np.testing.assert_array_equal(y['ambiguous'][:, 0], [[1, 0], [1, 0], [0, 0]])
        np.testing.assert_array_equal(y['branch_ambiguous'][:, 0], [[1, 1], [1, 1], [0, 0]])
        np.testing.assert_array_equal(y['eliminated'], y['eliminated_danger']+y['eliminated_legal'])
        np.testing.assert_array_equal(y['eliminated'], 3*y['displaced'])
        state = np.full(y['ambiguous'].shape, 'UNKNOWN')
        state[2] = 'PASS'
        y.update(gap=gap, stop=np.full_like(gap, .04), fresh=state.copy(), carry=state,
                 left=np.ones_like(state, int), left_carry=np.ones_like(state, int))
        self.assertEqual(live.validate(y)['unresolved_danger'].sum(), 2)
        y['carry'][1, 0, 1] = 'PASS'
        with self.assertRaises(ValueError):
            live.validate(y)


if __name__ == '__main__':
    unittest.main()
