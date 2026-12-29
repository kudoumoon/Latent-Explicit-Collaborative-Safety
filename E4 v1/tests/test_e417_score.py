import unittest

from experiments.E4_17_trajectory import score


def record():
    x = [[None]*13 for _ in range(16)]
    return dict(key='s00_w0', past='FREE', labels=['PENETRATION']*2+['CONTACT']+['UNKNOWN']*13,
                v1=dict(decisions=['PASS']*16), truth_gaps=[-.06, -.04, 0.]+[None]*13,
                grid_gaps=[None]*16, index=dict(gaps=x), dense=[a.copy() for a in x])


class TestScore(unittest.TestCase):
    def test_primary(self):
        r = record()
        for j in [0, 1, 3, 4, 5]:
            f = 7 if j >= 3 else 2
            r['index']['gaps'][j][f] = r['dense'][j][f] = -.02
        r['dense'][1][-1] = -.03
        rows = score.score_window(r, 'v1')
        self.assertEqual(len(rows), 3)
        self.assertEqual((rows[0]['shared'], rows[0]['oracle']), (7, 2))
        result = score.summarize(rows)
        self.assertEqual(result['interval'], [2/3, 2/3])
        self.assertTrue(result['stop'])
        p = result['table']['PENETRATION']['PASS']
        self.assertEqual((p['past_only'], p['current'], p['deep']), (1, 1, 1))

    def test_empty_and_ties(self):
        r = record()
        r['dense'][0][-1] = -.01
        r['dense'][1][0] = -.001
        row, other, _ = score.score_window(r, 'v1')
        self.assertFalse(row['index_single'])
        self.assertEqual((row['shared'], row['chosen'], row['oracle']), (0, -1, 12))
        self.assertTrue(other['none'])
        self.assertFalse(score.summarize([row])['stop'])
        r['past'] = 'PENETRATION'
        self.assertEqual(score.score_window(r, 'v1'), [])
        self.assertIsNone(score.summarize([])['interval'])
        r['past'] = 'UNKNOWN'
        self.assertEqual(score.reasons(r), ['prefix_outside']*16)

    def test_impossible_index(self):
        r = record()
        r['index']['gaps'][2][1] = -.05
        with self.assertRaises(ValueError):
            score.score_window(r, 'v1')

    def test_saved_camera_looks_down_negative_z(self):
        import numpy as np
        cv = np.array([[0., 0., 1., 4.], [1., 0., 0., 3.],
                       [0., 1., 0., 1.], [0., 0., 0., 1.]])
        paths = score.panel.proposals(cv)
        np.testing.assert_allclose(paths[0, 1], [4.45, 3., 1.])
        score.check_paths(paths, cv @ np.diag([1., -1., -1., 1.]))
        with self.assertRaises(ValueError):
            score.check_paths(paths, cv)
