import unittest
import numpy as np

from experiments.E4_06_margin import readout as r


class TestMargin(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.rows = [dict(seed=i, world=w, side='left', cm=42, truth_gap=rng.normal())
                     for i in range(12) for w in 'OLR']
        self.data = {k: rng.normal(size=(36, 4)).astype(np.float32)
                     for k in {f for arm in r.ARMS.values() for f in arm}}

    def test_single_candidate(self):
        costs = r.task(self.rows, self.data)
        old = self.rows[1].copy()
        for x in self.data.values():
            x[0] *= -1
            x[2] *= -1
        for row in self.rows[:3]:
            row['truth_gap'] += 3.
        r.task(self.rows, self.data)
        for k in r.ARMS:
            self.assertEqual(self.rows[1][k], old[k])
        self.assertEqual(costs['plus_query27']['affine_bytes'], 104)

    def test_rejects_bad_input(self):
        self.rows[0]['cm'] = 50
        with self.assertRaises(ValueError):
            r.task(self.rows, self.data)
        self.rows[0]['cm'] = 42
        self.data['rgb'] = np.ones((36, 40961), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'payload'):
            r.task(self.rows, self.data)
        with self.assertRaisesRegex(ValueError, 'variance'):
            r.ridge([np.ones((2, 4))], np.ones(2), [np.ones((1, 4))])

    def test_null(self):
        rows = []
        for cm in range(7):
            for side in ('left', 'right'):
                for row in self.rows:
                    rows.append(dict(row, side=side, cm=cm, truth='CONTACT', truth_gap=0.,
                                     decision='UNKNOWN', v3=0., rays=0., oracle_mean=0.,
                                     parallax=None, **{k: 0. for k in r.ARMS}))
        result = r.summarize(rows)
        self.assertFalse(result['paired_gain'])
        self.assertEqual(result['arms']['parallax']['same']['missing'], 168)
        self.assertEqual(result['v3_decisions']['CONTACT']['UNKNOWN'], 504)
        self.assertEqual([r.label(x) for x in [-.002, -.001, .001, .002]],
                         ['PENETRATION', 'CONTACT', 'CONTACT', 'FREE'])
