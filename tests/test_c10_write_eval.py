import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_67C9_motion.prepare import sha
from experiments.E4_67C10_evidence.cross_eval import CELLS, N
from experiments.E4_67C10_evidence.write_eval import (
    MASKS, MODES, PIXELS, PREP, SEEDS, frozen, history_ids, measure)


class HistoryWrites(unittest.TestCase):
    def test_reordered_history_and_no_cross_arm_lookup(self):
        raw = np.arange(3060).reshape(30, 3, 34)[:, ::-1, ::-1].copy()
        np.testing.assert_array_equal(history_ids(raw), np.arange(90).reshape(30, 3)[:, ::-1])
        raw[0, 0, 0], raw[0, 1, 0] = raw[0, 1, 0], raw[0, 0, 0]
        with self.assertRaises(ValueError):
            history_ids(raw)

    def test_fixed_cache_different_trajectory(self):
        x = np.zeros((1, 3, 34, N), np.uint8)
        cache = np.zeros((1, 3, 36), np.int32)
        for i in range(3):
            cache[0, i] = (np.arange(12)[:, None]*CELLS + np.arange(3) + 3*i).ravel()
            x[0, i, 2, 3*i] = 1
            x[0, i, 3, 3*i+1] = 2
            x[0, i, 4, 20] = 1
        support = x.any(-1)
        rows = dict(ix=np.arange(102).reshape(1, 3, 34), support=support, scene=np.array([0]),
                    disjoint=np.array([[2, 36, 70], [3, 37, 71]]), **{k: support for k in MASKS})
        summary, raw = measure(x, cache, 'four', rows)
        self.assertEqual(summary['hits'], 6)
        self.assertEqual(summary['swap_hits'], [0, 0])
        self.assertEqual(summary['joint'], 3)
        self.assertEqual(summary['unique_pixels'], 432)
        self.assertEqual(raw['counts'][0, 0, 1:5].tolist(), [0, 1, 2, 0])
        cache[0, 0, 0] = cache[0, 0, 1]
        with self.assertRaises(ValueError):
            measure(x, cache, 'four', rows)

    def test_receipts_and_prior(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            weights = {}
            for mode in MODES:
                for seed in SEEDS:
                    name = f'{mode}_{seed}'
                    w = path/(name+'.pt')
                    w.write_bytes(name.encode())
                    weights[name] = sha(w)
            data = {}
            for grid, size in PIXELS.items():
                k = 144//size
                row = np.zeros(k, np.int32)
                if k > 1:
                    row[:] = (np.arange(12)[:, None]*CELLS + np.arange(k//12)).ravel()
                for name in [*weights, 'replace_1051', 'replace_2027', 'prior']:
                    data[name+'_'+grid] = np.tile(row, (90, 1))
            pins = ['a', 'b', 'c']
            def seal():
                np.savez(path/'addresses.npz', **data)
                (path/'done.json').write_text(json.dumps(dict(prep=PREP, parts=pins,
                    weights=weights, seeds=SEEDS, steps=5, addresses=sha(path/'addresses.npz'))))
            (path/'exit').write_text('0')
            seal()
            self.assertEqual(len(frozen(path, pins)), 45)
            with self.assertRaises(ValueError):
                frozen(path, pins[::-1])
            data['prior_block'][3, 0] += 1
            seal()
            with self.assertRaises(ValueError):
                frozen(path, pins)
            data['prior_block'][3, 0] -= 1
            seal()
            w.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                frozen(path, pins)
