import io
import itertools
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.E4_67C23_relation import opportunity as b


class Opportunity(unittest.TestCase):
    def test_target_is_each_predecessor_not_only_already_certified(self):
        # Two near sources, only one observed. Either would reach the unexplained successor.
        grid = b.renew.grid()
        center = np.linalg.norm(grid, axis=1).argmin()
        near = np.argsort(np.linalg.norm(grid-grid[center], axis=1))
        pending = np.arange(len(grid)) == center
        np.testing.assert_equal(b.reverse(near[[1, 2, -1]], pending), [True, True, False])
        np.testing.assert_equal(b.reverse(near[[1, 2]], ~np.ones_like(pending)), [False, False])

    def test_member_selection_and_fold_boundary(self):
        stream = io.BytesIO()
        xyz = np.arange(4*64*3, dtype=float).reshape(4, 64, 3)
        np.save(stream, xyz)
        raw = stream.getvalue()
        np.testing.assert_equal(list(b.requested_rows(io.BytesIO(raw), [2, 0])), xyz[[2, 0]])
        for invalid in ([-1], [4], [0, 0]):
            with self.assertRaises(ValueError):
                list(b.requested_rows(io.BytesIO(raw), invalid))
        with self.assertRaisesRegex(ValueError, 'family crossed'):
            b.labels(None, [SimpleNamespace(family=1)], {0, 2})

    def test_fold_ignores_held_features_and_rejects_held_labels(self):
        rng = np.random.default_rng(122)
        cases = [SimpleNamespace(family=i//2, n=i, cells=np.arange(i+1),
                                 x={k: rng.normal(size=(i+1, 4)) for k in b.retain.LEARN})
                 for i in range(6)]
        target = {c.n: c.cells % 2 == 0 for c in cases if c.family != 1}
        model = b.train(cases, target, 1)
        for c in cases:
            if c.family == 1:
                c.x = {}
        check = b.train(cases, target, 1)
        for key in model:
            np.testing.assert_equal(model[key], check[key])
        target[2] = np.zeros(3, bool)
        with self.assertRaisesRegex(ValueError, 'fold membership'):
            b.train(cases, target, 1)

    def test_constant_training_column_cannot_influence_predictions(self):
        x = np.column_stack([np.arange(6), np.ones(6)])
        w = b.fit(x, np.arange(6) >= 3, np.ones(6))
        self.assertGreater(w[1], 0.)
        self.assertEqual(w[2], 0.)

    def test_union_maximum_against_exhaustive_search(self):
        rng = np.random.default_rng(673)
        for m in (0, 1, 9):
            brake = rng.random((7, m)) > .6
            brake[0] = True
            bits = rng.random((7, 12)) > .6
            bits[:, 2] = bits[:, 1]
            for weights in (np.ones(12), np.zeros(12), rng.random(12)):
                keep = b.maximum_cover(brake, bits, weights, 3)
                valid = [list(x) for x in itertools.combinations(range(7), 3)
                         if brake[list(x)].any(0).all()]
                self.assertIn(list(keep), valid)
                self.assertAlmostEqual(weights @ bits[keep].any(0),
                                       max(weights @ bits[x].any(0) for x in valid), places=7)

    def test_infeasible_brake_does_not_fall_back(self):
        with self.assertRaisesRegex(ValueError, 'retention optimization'):
            b.maximum_cover(np.eye(3, dtype=bool), np.ones((3, 2), bool), np.ones(2), 2)

    def test_selection_has_no_future_argument_and_only_changes_unprotected_rows(self):
        c = SimpleNamespace(cells=np.arange(2), visible=np.array([True, False]),
                            changeable=False, x={'geometry': np.eye(2)})
        scores, choices = b.select(c, {'geometry': np.array([0., 5., -5.])})
        self.assertGreater(scores['geometry'][0], scores['geometry'][1])
        self.assertFalse(choices)
