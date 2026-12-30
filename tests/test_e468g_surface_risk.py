"""G9 scoring: synthetic controls only. Tests never use held-out histories."""
import unittest
import numpy as np

from experiments.E4_68G_relations import surface_risk as r, surface_access as access


def fixture():
    action = np.zeros((39, 34, 3))
    action[:, 2, 0] = 1.
    action[:, 3, 1] = 1.
    y = np.zeros((39, 34), dtype=bool)
    y[0, 2] = y[1, 3] = True
    held = dict(y=y, contact=np.zeros_like(y), flip=r.flips(y), hidden=y.copy(),
                refute=y.copy(), residual=y.copy(), located=y.copy())
    held['contact'][0, 3] = True
    held['located'][1, 3] = False
    return action, held


class Risk(unittest.TestCase):
    def test_unlike_actions_and_histories(self):
        a, held = fixture()
        p = np.where(held['y'], .5, .1)
        q = np.full_like(p, .25)
        rec = r.score(p, q, a, held)
        self.assertEqual(rec['joint'], 1)
        self.assertEqual(rec['swap']['win'], 4)
        self.assertEqual(rec['alt']['win'], 2)
        self.assertEqual(rec['groups']['flip']['n'], 6)
        self.assertEqual(rec['groups']['residual']['missed'], 0)
        self.assertEqual(rec['recovered'], 2)
        self.assertAlmostEqual(rec['brier'], np.mean(rec['parents']))
        self.assertEqual(r.score(q, p, a, held)['new_miss'], 2)
        self.assertEqual(r.score(q, p, a, held)['joint'], 0)

    def test_invalid_values_not_ignored(self):
        a, held = fixture()
        for invalid in [np.inf, np.nan, -.01, 1.1]:
            with self.assertRaises(ValueError):
                r.score(np.full_like(held['y'], invalid, dtype=float), held['y'], a, held)

    def test_shared_tickets_and_overlaps(self):
        values = np.arange(24).reshape(2, 3, 4)
        ids = np.array([[0, 2], [3, 1]])
        for i, row in enumerate(r.take(values, ids)):
            np.testing.assert_array_equal(row, values[i][:, ids[i]])
        for addr in (np.array([[0, 1], [1, 1]]), ids-1, ids+1, ids.astype(float)):
            with self.assertRaises(ValueError):
                r.take(values, addr)

    def test_no_phantom_effect_of_unknown_flow(self):
        a, _ = fixture()
        z = np.ones((39, 49, 30, 52))
        z[0, 42, 0, 0] = 0
        z[1, 48, 0, 0] = 3
        values = r.center(dict(action=a, k=np.repeat(np.eye(3)[None], 39, axis=0), z=z),
                          np.zeros((39, 1), dtype=int))
        np.testing.assert_array_equal(values[0, 0], np.zeros(7))
        np.testing.assert_allclose(values[1, 0], [0, 0, 0, 12, 12, 0, 1], atol=1.e-9)
        self.assertEqual(r.flow_error(values, values)['pair_mm'], 0.)
        self.assertEqual(r.flow_error(values, values)['coverage_mae'], 0.)

    def test_effects_are_incremental(self):
        a, held = fixture()
        safe = np.zeros((39, 34))
        ticket = np.zeros((39, 4, 7))
        row = {k: safe for k in (*r.STAGES, 'q0', 'q1', 't1', 't2', 't3')}
        row['selected'] = ticket
        row['t2'] = np.where(held['y'], .7, .1)
        row['measured'] = row['t2']
        private = {}
        results, delta = access.summarize_access(dict(surface=[row]*3), a, held, ticket, private)
        self.assertEqual([v['new_miss'] for v in delta], [0, 0, 2, 0])
        self.assertEqual([v['recovered'] for v in delta], [0, 2, 0, 2])
        self.assertEqual(results['surface']['mean']['scores']['measured']['joint'], 1)
        self.assertEqual(private['path'].shape, (5, 39, 34))

    def test_float64_ensemble(self):
        rows = [{k: np.array([v], dtype=np.float32)
                 for k in (*r.STAGES, 'q0', 'q1', 'selected')} for v in (1., 1.e-8, -1.)]
        self.assertGreater(r.aggregate(rows)['selected'].item(), 0.)
        with self.assertRaises(ValueError):
            r.aggregate(rows[:2])
