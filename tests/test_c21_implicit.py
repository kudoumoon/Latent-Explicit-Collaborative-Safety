"""Synthetic CF unit tests. No access to experimental outputs."""
import unittest
import numpy as np

from experiments.E4_67C21_review import implicit as m


class Reversal(unittest.TestCase):
    def test_both_cycles_and_label_order_blind(self):
        ix = np.arange(3060).reshape(30, 3, 34)
        a = np.zeros((90, 34, 3))
        x = m.roster(ix, a)
        np.testing.assert_array_equal(x, m.roster(ix[::-1, ::-1], a))
        self.assertEqual(set(x[:, 0]), {1, 2})
        rows = np.array([[1, 35, 3, 37], [1, 69, 3, 71]])
        values = {'swap1': np.ones((90, 34)), 'swap2': np.full((90, 34), 2)}
        v = m.paired_values(values, 'swap', rows, x)
        np.testing.assert_array_equal(v, [[2, 1, 2, 1], [1, 2, 1, 2]])
        with self.assertRaises(ValueError):
            m.paired_values(values, 'swap', np.array([[1, 103, 2, 104]]), x)
        a[0, 1, 1] = 1
        with self.assertRaises(ValueError):
            m.roster(ix, a)

    def test_address_exchange_matches_id_and_clock(self):
        c = m.CELLS
        a, d = np.array([2, 1, c, c+2]), np.array([1, 2, c, c+1])
        h, v = np.arange(4)[:, None], np.arange(4, 8)[:, None]
        t = np.array([0, 0, 1, 1])
        z, w, idx = m.exchange(a, d, t, t, h, v)
        np.testing.assert_array_equal(idx, [[1, 0, 2, -1], [0, 1, 2, -1]])
        np.testing.assert_array_equal(z[:, 0], [5, 4, 6, 3])
        np.testing.assert_array_equal(w[:, 0], [4, 5, 6, 3])
        np.testing.assert_array_equal(h[:, 0], np.arange(4))
        with self.assertRaises(ValueError):
            m.exchange(a, d, t, t+1, h, v)
        z, w, idx = m.exchange(a, d+10, t, t, h, v)
        self.assertTrue((idx == -1).all())
        np.testing.assert_array_equal(z, h)
        np.testing.assert_array_equal(w, h)

    def test_strict_reverse_unreachable_by_addition(self):
        moves = np.array([[.4, .4, -.5, -.5]])
        s = moves+np.array([[.5, -.5, .5, -.5]])
        target = np.array([[True, False, False, True]])
        self.assertFalse(m.flags(s, target)['both_rank'][0])
        full = m.flags(np.array([[1., -1., -2., 2.]]), target)
        self.assertTrue(all(full[k][0] for k in ('both_rank', 'four_correct', 'all_rank')))
        tied = m.flags(np.array([[1., -1., 1., 2.]]), target)
        self.assertFalse(tied['both_rank'][0])
        self.assertTrue(tied['rank_tie'][0])
        a = np.array([[.2, -1., -.2, -.1]])
        r = m.flags(a, np.array([[True, False, False, False]]))
        self.assertTrue(r['history_contrast'][0])
        self.assertTrue(r['four_correct'][0])

    def test_all_stable_without_stops_or_contacts(self):
        y = np.full((1, 3, 34), 2)
        y[:, :, 2:6] = [0, 0, 1, 1]
        y[:, :, 0] = 0
        gate = np.ones_like(y, bool)
        stable = dict(m.stable_rectangles(y, gate))
        self.assertEqual([len(x[0]) for x in stable.values()], [3, 12, 3])
        self.assertTrue((stable['stable_mixed'][4] >= 4).all())
        gate[:, 0, 4] = False
        stable = dict(m.stable_rectangles(y, gate))
        self.assertEqual([len(x[0]) for x in stable.values()], [3, 8, 1])

    def test_profile_geometry_decomposition(self):
        rng = np.random.default_rng(21)
        phi, info = rng.random((1, 3, 12, 12)), rng.random((1, 12, 12))
        x = rng.random((1, 3, 7))
        old, new = rng.random((2, 1, 3, 12))
        fixed = [x, m.e.ordinary(phi)]
        features = [*fixed, *m.e.focused(phi, info, old)]
        n = sum(b.shape[-1] for b in features)
        weights = dict(weight=rng.normal(size=n+1), scales=rng.random((2, n)))
        z = m.e.readout(features, weights)
        s, c = m.intervention(phi, info, x, old, new, weights)
        other = m.e.readout([*fixed, *m.e.focused(phi, info, new)], weights)
        np.testing.assert_allclose(s+c, z+other, atol=1e-10)
        _, same = m.intervention(phi, info, x, old, old+1, weights)
        np.testing.assert_array_equal(same, z)

    def test_scene_weighting_and_empty_strata(self):
        g, p = np.array([0, 0, 1]), np.array([0, 0, 2])
        t = m.cluster(g, p, np.array([0, 1]), np.array([True, False, True]))
        self.assertEqual([t['pair_all'], t['pair_any'], t['macro']], [1, 2, .75])
        self.assertEqual(m.cluster([], [], [], []), {'n': 0})

    def test_coverage_includes_unmatched_directions(self):
        mapping = np.full((2, 90, 2, 144), -1, int)
        mapping[0, 0, 0, :4] = [0, 1, 2, 3]
        actions = np.zeros((90, 34, 3))
        actions[0, 1, 0] = 1.
        x = dict(mapping=mapping, actions=actions, errors=np.zeros((90, 3)),
                 changed=mapping[:, :, 0] >= 0)
        label = np.full((90, 34), 'BLOCK')
        y = dict(label=label, v3=np.full(label.shape, 'UNKNOWN'))
        idx = dict(H=np.broadcast_to(np.arange(4), (90, 34, 4)))
        report = m.coverage(x, idx, y)
        self.assertEqual(report['no_match'], 179)
        self.assertEqual(report['top4']['moving']['matched'], 4)
        self.assertEqual(report['top4']['moving']['no_match'], 1)
        self.assertEqual(report['top4']['moving']['addresses'], 8)
