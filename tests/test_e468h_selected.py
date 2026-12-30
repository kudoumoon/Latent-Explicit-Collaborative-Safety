import unittest

import numpy as np

from experiments.E4_68H_relations import selected as h


class Selected(unittest.TestCase):
    def test_individual(self):
        a = np.zeros((39, 34, 4), bool)
        a[1, 12, 2] = True
        choice = np.ones((39, 34), int)
        self.assertFalse(h.pick_second(a, choice).any())
        choice[1, 12] = 2
        self.assertEqual(h.pick_second(a, choice).sum(), 1)
        post = np.ones((39, 34, 4, 2, 6), bool)
        v = h.activated(dict(before=~post, local=post), choice)
        self.assertEqual(v[1, 12, :, 0, 0].tolist(), [True, False, True, False])
        self.assertEqual(v[1, 13, :, 0, 0].tolist(), [True, True, False, False])
        choice[1, 12] = 0
        with self.assertRaises(ValueError):
            h.pick_second(a, choice)

    def test_shift_only_updates(self):
        x = np.zeros((1, 1, 4, 2, 6), bool)
        x[..., 0] = True
        x[:, :, 0, 1, 2] = True
        y = x.copy()
        y[:, :, 0, 1, 2] = False
        y[:, :, 1, 1, 4] = True
        masks = dict(before=x, local=y)
        np.testing.assert_array_equal(h.move_updates(masks, 0), y)
        z = h.move_updates(masks, 1)
        np.testing.assert_array_equal(z[..., :4], x[..., :4])
        self.assertTrue(z[0, 0, 2, 1, 4])
        self.assertEqual(z[..., 4].sum(), 1)
