import unittest
import numpy as np

from experiments.E4_67C8E_components.components import fields, compare, strata, grouped
from experiments.E4_67C8E_components.run import nominations, exits


class Components(unittest.TestCase):
    def test_active_decomposition(self):
        r = np.zeros((390, 8))
        r[0, :3] = [1, 6, 2]
        v = fields(r)
        np.testing.assert_allclose(v['m'][0, :3], [3]*3)
        np.testing.assert_allclose(v['cs'], r-v['m'])
        np.testing.assert_allclose(v['mc']-v['s'], v['flip'])
        np.testing.assert_allclose(v['slot'][4], r[0]/390)
        self.assertEqual(v['shift'][13, 0], 1)
        r[0, 3] = 1
        with self.assertRaises(ValueError):
            fields(r)

    def test_match_strict_and_equal_positive_weight(self):
        d = np.zeros((780, 8), int)
        h = np.zeros_like(d, float)
        support = np.zeros(len(d), bool)
        d[:4, 0] = [2, 2, 2, 4]
        d[390, 0] = 2
        support[[0, 3, 390, 391]] = True
        h[:3, 0] = [3, 1, 3]
        t = compare(h, np.zeros_like(h), d, support)
        self.assertEqual([t[k] for k in ('points', 'live', 'matched', 'comparisons')], [4, 3, 1, 2])
        np.testing.assert_allclose(t['stats']['H'], [.75, 1])
        np.testing.assert_allclose(t['stats']['shift'], [.5, 0])
        np.testing.assert_allclose(compare(h, h, d, support, h)['stats']['H'], [.5, 0])

    def test_identifiability(self):
        d = np.array([[1, 1, 0], [2, 1, 1], [0, 2, 1], [0, 0, 0]])
        e = np.array([[2, 0, 0], [2, 4, 2], [0, 2, 0], [1, 2, 3]])
        t = strata(d, e, np.array([False, True, True, True]))
        self.assertEqual(t, dict(none=[1, 0, 1, 0], same=[1, 1, 1, 1], different=[1, 1, 1, 1]))

    def test_equal_groups(self):
        self.assertIsNone(grouped([]))
        self.assertIsNone(grouped([('x', 2)])['leave'])
        z = grouped([('y', 3), ('x', 1), ('x', 1)])
        self.assertEqual((z['macro'], z['leave']), (2, [1, 3]))

    def test_no_cg_fallback(self):
        ray = np.eye(3, 80)
        prob = np.zeros((3, 82))
        values = np.array([1, 4, 3])
        self.assertEqual(nominations(values, ray, prob), dict(c4=[1, 2], cg=[1]))
        prob[0, 0] = 1
        self.assertEqual(nominations(values, ray, prob)['cg'], [1, 0])

    def test_split(self):
        row = dict(labels=['BLOCK', 'STOP', 'BLOCK'], supported=[True, False], group='g',
                   logits=dict(original=[-1, None, 0]), hits=dict(original=[0, 0], m=[1, 0]),
                   top=dict(original=[2, -1, 3], m=[1, -1, 3]))
        t = exits([row], 'original', 'm')
        self.assertEqual(t['supported']['only_hit'], 1)
        self.assertEqual(t['missing']['only_alarm'], 1)
        self.assertEqual(t['all']['rescued'], 1)
