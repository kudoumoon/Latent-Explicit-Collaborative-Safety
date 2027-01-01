import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import group_bank as gb


class Bank(unittest.TestCase):
    def test_training_separation(self):
        fold = np.arange(162) % 4
        ix = gb.roster(fold)
        self.assertEqual(ix.shape, (279, 2))
        held = ix[:, 1] == fold[ix[:, 0]]
        np.testing.assert_array_equal(ix[held, 0], np.arange(162))
        for k in range(4):
            np.testing.assert_array_equal(ix[(ix[:, 1] == k) & ~held, 0],
                                          np.flatnonzero(fold[:39] != k))

    def test_missing_split(self):
        with self.assertRaises(ValueError):
            gb.roster(np.zeros(162, int))

    def test_moments(self):
        shape = (1, 3, 2, 2)
        delta = torch.ones(*shape, 3)
        valid = torch.ones(shape, dtype=torch.bool)
        valid[0, :, 0, 0] = False
        delta[0, :, 0, 0] = 7
        look = torch.full((1, 2, 2, 2, 3), .25)
        obs = gb.al.transfer.rf.Edges(torch.zeros(*shape, 8), look, -look, valid, delta)
        for arm, sign in [('geometry', 0), ('hy', 1), ('shifted', -1)]:
            d, conc, a = gb.expectation(obs, arm, torch.zeros(17, dtype=torch.float64))
            np.testing.assert_array_equal(d.numpy(), 1.)
            np.testing.assert_array_equal(conc.numpy(), [[1, .5]]*3)
            np.testing.assert_array_equal(a.numpy(), .25*sign)
