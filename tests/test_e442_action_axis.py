import unittest
import numpy as np

from experiments.E4_42_action_axis import metrics, run


class ActionContrast(unittest.TestCase):
    def test_orthogonal_direction_prevents_useful_boost(self):
        t = np.zeros((32, 3))
        t[0] = 1
        d = .1*t
        d[1] = 1
        row = metrics.pair(d, 0*t, t, 0*t, True)
        self.assertAlmostEqual(row['g'], .1)
        self.assertGreater(row['boost'], row['base'])
        self.assertFalse(row['predicted_boost_win'])

    def test_nonnegative_cone_and_local_bound(self):
        d = np.ones((32, 2))
        ref = d.copy()
        ref[:, 0] = 2
        ref[:, 1] = 0
        effect = metrics.loss_bounds(d, d*0, ref)
        self.assertEqual(effect['global_max'], 0)
        self.assertEqual(effect['token_max'], 32)
        self.assertEqual(effect['base'], 64)
        self.assertGreater(effect['exchange'], effect['base'])

    def test_zero_action_and_reference(self):
        t = np.ones((32, 2))
        effect = metrics.pair(t, t, t, 0*t, True)
        self.assertEqual(effect['credit'], .5)
        self.assertIsNone(effect['cosine'])
        self.assertEqual(effect['token_max'], 0)
        self.assertEqual(effect['global_max'], 0)
        with self.assertRaises(ValueError):
            metrics.direction(t, 0*t, t, t)

    def test_exact_positive_boost_and_exchange(self):
        x = np.arange(64, dtype=float).reshape(32, 2)
        result = metrics.pair(x, -x, x*2, -x*2, True)
        self.assertEqual(result['g'], .5)
        self.assertEqual(result['boost'], 0)
        self.assertEqual(result['global_max'], result['base'])
        self.assertEqual(result['token_max'], result['base'])
        self.assertGreater(result['exchange'], result['average'])

    def test_ieee_rounding_and_signed_zero(self):
        raw = np.array([0x3f808000, 0x3f818000, 0xc0000001, 0x80000000], np.uint32)
        bits = run.bf16(raw.view(np.float32))
        np.testing.assert_array_equal(bits, [0x3f80, 0x3f82, 0xc000, 0x8000])

    def test_cases_and_quota(self):
        rows = list(metrics.indices())
        self.assertEqual(len(rows), 864)
        self.assertEqual(len(set(rows)), 864)
        self.assertEqual(sum(stage == 'last' for _, _, stage, _, _ in rows), 192)
        self.assertEqual(sum(stage == 'roundtrip' for _, _, stage, _, _ in rows), 48)
        with self.assertRaises(ValueError):
            metrics.summarize([])

    def test_complete_toy_comparison(self):
        x = np.arange(64, dtype=float).reshape(32, 2)
        rows = []
        for s, world, stage, n, anchor in metrics.indices():
            amount = {'static': 0, 'roundtrip': 1}.get(stage, .5)
            result = metrics.pair(x*amount, -x*amount, x, -x, stage in ('clean', 'last'))
            rows.append(dict(seed=s, world=world, stage=stage, n=n, anchor=anchor,
                             full=result, center=result))
        result = metrics.summarize(rows[::-1])
        self.assertTrue(all(result['gates'].values()))
        self.assertIsNone(result['effects']['static_full']['stats']['cosine'])
        self.assertEqual(result['effects']['last_full']['layouts'][0]['count'], 16)
        with self.assertRaises(ValueError):
            metrics.summarize(rows[:-1]+[rows[0]])
