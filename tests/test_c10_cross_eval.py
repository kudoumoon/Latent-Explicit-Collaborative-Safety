import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_67C9_motion.prepare import sha
from experiments.E4_67C10_evidence.cross_eval import (
    CELLS, LIVE, N, PIXELS, check_budget, contrast, cost, load_addresses, proposals, replay)


class CrossBudget(unittest.TestCase):
    def make_bank(self):
        live = np.ones((2, 34), bool)
        live[0, 8] = live[1, 11] = False
        old = {'keep': np.nonzero(live)[1].reshape(2, 33)}
        model, prior = {}, {}
        for grid, size in PIXELS.items():
            width = 144//size
            x = np.zeros((2, 34, width), dtype=np.int32)
            if grid == 'block':
                x[live] = 7
            else:
                x[live] = (np.arange(12)[:, None]*CELLS+np.arange(width//12)).ravel()
                for prefix in ('geo', 'prior'):
                    old[prefix+'_'+grid] = x[live].reshape(2, 33, width).copy()
            prior['prior_'+grid] = x
            model['shift_H_1051_'+grid] = x.copy()
        first = {'shift_H_1051': np.full((2, 34, 3), 7.)}
        return prior, model, old, first, live

    def test_stop_and_grid_contract(self):
        _, model, _, _, live = self.make_bank()
        for grid in ('one', 'four'):
            x = model['shift_H_1051_'+grid]
            check_budget(x, grid, live)
            for idx, value in [((0, 8, 0), 11), ((1, 0, 1), 0), ((1, 0, 0), CELLS+22)]:
                bad = x.copy()
                bad[idx] = value
                with self.assertRaises(ValueError):
                    check_budget(bad, grid, live)
            with self.assertRaises(ValueError):
                check_budget(x.astype(np.float64), grid, live)

    def test_canonical_order_and_source(self):
        data = self.make_bank()
        self.assertEqual(len(proposals(*data)), 8)
        prior, model, old, first, live = data
        old['keep'][0, :2] = [1, 0]
        with self.assertRaises(ValueError):
            proposals(*data)
        old['keep'][0, :2] = [0, 1]
        prior['prior_four'][1, 2, 0] = 99
        with self.assertRaises(ValueError):
            proposals(*data)
        prior['prior_four'][1, 2, 0] = 0
        first['shift_H_1051'][0, 4, 0] = 70.
        with self.assertRaises(ValueError):
            proposals(*data)

    def test_unmerged_queries_and_reused_cost(self):
        address = np.zeros((1, 3, 34, 2), dtype=int)
        address[..., 1] = 1
        address[:, :, 1] = 0
        counts = np.zeros((1, 3, 34, N), np.uint8)
        for branch in range(3):
            for action in (2, 3):
                cell = 2+2*branch+action-2
                counts[0, branch, action, cell] = 1
                address[0, branch, action, 1] = cell
        separate = (np.arange(3)*34+2, np.arange(3)*34+3)
        def measure():
            return replay(counts, address, 'four', counts.any(-1),
                          np.array([0]), separate, {'selected': counts.any(-1)})[0]
        x = measure()
        self.assertEqual(x['joint'], 3)
        self.assertEqual(x['swap_hits'], [0, 0])
        self.assertEqual(x['action_swap_joint'], 0)
        self.assertEqual(x['strata_hits']['selected'], 6)
        self.assertEqual(x['scene_history_gap'], 1.)
        self.assertEqual(x['unique_pixels'], 4*3*4)
        address[:, :, [2, 3]] = address[:, :, [3, 2]]
        result = measure()
        self.assertEqual(result['hits'], 0)
        self.assertEqual(result['action_swap_joint'], 3)
        self.assertEqual(result['unique_pixels'], x['unique_pixels'])
        address[:, :, ~LIVE] = 9
        self.assertTrue((cost(address, 4) == 16).all())

    def test_scene_contrast(self):
        a = dict(by_scene=[0, 1, 2], joint=4)
        b = dict(by_scene=[0, 0, 3], joint=1)
        left, right = np.eye(2, dtype=bool)
        delta = contrast(a, b, left, right, np.array([0, 1, 4]))
        self.assertEqual(delta, [1, 1, 3, 1, 1, .375, -.25, 1.])

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            (d/'exit').write_text('0')
            np.savez(d/'addresses.npz', a=np.arange(5))
            (d/'done.json').write_text(json.dumps(dict(parts=['x', 'y', 'z'],
                                                       addresses=sha(d/'addresses.npz'))))
            np.testing.assert_array_equal(load_addresses(d, ['x', 'y', 'z'])['a'], np.arange(5))
            with self.assertRaises(ValueError):
                load_addresses(d, ['z', 'y', 'x'])
            np.savez(d/'addresses.npz', a=np.arange(4))
            with self.assertRaises(ValueError):
                load_addresses(d, ['x', 'y', 'z'])
