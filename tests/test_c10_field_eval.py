import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_67C9_motion.prepare import sha
from experiments.E4_67C10_evidence.field_eval import N, evaluate, pairs, sealed, tally


class FieldEvaluation(unittest.TestCase):
    def test_empty_and_wrong_address(self):
        data = np.array([[1, 1, 1], [0, 1, 1], [0, 1, 0], [1, 1, 0]], dtype=bool)
        x = tally(*data)
        self.assertEqual(x['precision'], .5)
        self.assertEqual(x['high_hits'], 1)
        self.assertEqual(x['high_on_empty'], 1)
        y = tally(*np.zeros_like(data))
        for k in ['precision', 'high_recall', 'recall']:
            self.assertIsNone(y[k])

    def test_history_action_and_stops(self):
        c = np.zeros((1, 3, 34, N), dtype=np.uint8)
        q = np.zeros((1, 3, 34, 3))
        q[:, :, 1, 1] = 1.  # STOP should contribute neither cost nor precision.
        for i in range(3):
            for j in [2, 3]:
                addr = 3*i+j
                c[0, i, j, addr] = 1
                q[0, i, j] = [addr, .9, 2.]
        p = dict(pairs(c.any(-1), c))
        r, audit = evaluate(q, c, p, {}, np.array([0]))
        self.assertEqual(r['all']['high'], 6)
        self.assertEqual(r['all']['opened'], 9)
        self.assertEqual(r['all']['high_opened'], 6)
        self.assertEqual(r['all']['swapped_hits'], [0, 0])
        self.assertEqual(r['all']['scene_history_gap'], 1.)
        self.assertEqual(r['action']['separate']['joint'], 3)
        self.assertEqual(r['history']['separate']['joint'], 6)
        self.assertEqual(r['history']['separate']['cross_joint'], 0)
        self.assertEqual(audit[..., 0].sum(), 6)
        q[:, :, [2, 3]] = q[:, :, [3, 2]]
        r, _ = evaluate(q, c, p, {}, np.array([0]))
        self.assertEqual(r['action']['separate']['scene_gap'], -1.)
        self.assertEqual(r['all']['high_wrong_block'], 6)

    def test_common_address(self):
        c = np.zeros((1, 3, 34, N), dtype=np.uint8)
        c[0, :, 2:4, 0] = 1
        q = np.zeros((1, 3, 34, 3))
        p = dict(pairs(c.any(-1), c))
        r, _ = evaluate(q, c, p, {}, np.array([0]))
        self.assertIsNone(r['action']['separate']['scene_joint'])
        self.assertEqual(r['history']['both']['cross_joint'], 6)
        self.assertEqual(r['all']['scene_history_gap'], 0.)
        self.assertEqual(r['all']['opened'], 3)
        self.assertIsNone(r['all']['precision'])

    def test_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/'exit').write_text('0')
            parts = [p/f'p{i}' for i in range(3)]
            for f in parts:
                f.mkdir()
                (f/'done.json').write_text(f.name)
            pins = [sha(f/'done.json') for f in parts]
            q = np.zeros((90, 34, 3))
            def write():
                np.savez(p/'predictions.npz', example=q)
                meta = dict(names=['example'], parts=pins, predictions=sha(p/'predictions.npz'))
                (p/'done.json').write_text(json.dumps(meta))
            write()
            np.testing.assert_array_equal(sealed(p, parts)[0]['example'], q)
            with self.assertRaises(ValueError):
                sealed(p, parts[::-1])
            for bad in [N, .5, -1, np.nan]:
                q[0, 0, 0] = bad
                write()
                with self.assertRaises(ValueError):
                    sealed(p, parts)
