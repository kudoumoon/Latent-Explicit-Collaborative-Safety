import unittest

import numpy as np

from experiments.E4_67C26_update import policy as p


class PolicyTest(unittest.TestCase):
    def test_equal_price_witness(self):
        bits = np.array([[1, 0], [0, 1], [1, 0], [0, 0]], bool)
        minimum = np.array([0, 1])
        pair = p.witnesses(bits, 2, minimum)
        self.assertTrue(bits[pair[0]].any(0).all())
        self.assertFalse(bits[pair[1]].any(0).all())
        self.assertIsNone(p.witnesses(bits, 1, minimum))
        self.assertIsNone(p.witnesses(bits, 4, minimum))

    def test_equal_gate_and_stopping(self):
        scores = np.zeros((2, len(p.LEARN), len(p.MENU)))
        scores[0, p.LEARN.index('H'), 1] = .5
        choices = p.arms(scores, np.array([.1, .9]))
        for name in p.MENU + p.LEARN:
            self.assertTrue(choices[name][0].all())
            np.testing.assert_array_equal(choices['matched_'+name][0], [True, False])
        np.testing.assert_array_equal(choices['stop_H'][1], [1, 0])
        np.testing.assert_array_equal(choices['risk'][0], [False, True])

    def test_fold_and_constant_labels(self):
        x = np.random.default_rng(3).normal(size=(6, len(p.MENU), 4))
        data = {f'{name}_{k}': x for name in p.LEARN for k in p.BUDGETS}
        data['family'] = np.repeat(np.arange(3), 2)
        y = np.full((4, len(p.BUDGETS), len(p.MENU)), 'UNKNOWN')
        fit = p.decide(data, 0, np.arange(2, 6), y)
        np.testing.assert_array_equal(fit['test'], [0, 1])
        self.assertFalse(fit['scores'].any())
        with self.assertRaisesRegex(ValueError, 'training fold'):
            p.decide(data, 0, np.arange(4), y)

    def test_synthetic_visible_menu(self):
        cols = np.arange(278, 342)
        theta = p.seg.b.THETA[cols]
        xyz = np.column_stack([np.sin(theta), np.cos(theta)-.3, np.ones(64)])
        a = dict(axes=np.array([[[0., 1.]]]), ids=np.arange(9).reshape(1, 1, 9))
        pred = {}
        for tag in p.LEARN[2:]:
            pred[tag+'_risk'] = np.zeros((1, 1, 3))
            pred[tag+'_rank'] = np.zeros((1, 1, 3), int)
            pred[tag+'_tile'] = np.zeros((1, 1, 9, 3))
        active = p.seg.necessary(0, .75, .625)
        order, features = p.menu(a, pred, (0, 0, 0), cols, cols, xyz, active)
        self.assertEqual(order.shape, (len(p.MENU), 64))
        self.assertTrue(all(np.isfinite(v).all() for v in features.values()))


if __name__ == '__main__':
    unittest.main()
