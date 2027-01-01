from itertools import product
import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import action_contrast as ac
from tests import test_e468m_aligned_consequence as alignment_test


class Contrast(unittest.TestCase):
    def test_joint_reproduces_and_extra_reweights(self):
        helper = alignment_test.Alignment()
        helper.setUp()
        rows = torch.tensor([[0, 1, 0, 1], [2, 3, 1, 2]])
        mass = torch.tensor([.5, .5], dtype=torch.double)
        args = (*helper.args, rows, mass)
        base, trace = ac.al.loss(helper.theta, *helper.args, 'joint')
        joint, report = ac.loss(helper.theta, *args, 'joint')
        self.assertEqual(base.item(), joint.item())
        extra = ac.loss(helper.theta, *args, 'extra')[0]
        self.assertAlmostEqual((extra-joint).item(), trace[2].item(), places=12)
        for mode in ('change', 'interaction'):
            self.assertTrue(torch.autograd.gradcheck(
                lambda w: ac.loss(w, *args, mode)[0], helper.theta))

    def test_interval_endpoints_independent_enumeration(self):
        lo = torch.tensor([[1., 4.], [2., -3.]], dtype=torch.double)
        hi = lo + torch.tensor([[.1, .2], [.3, .4]])
        rows = torch.tensor([[0, 1, 0, 1]])
        for mode, sign in [('change', 1), ('interaction', -1)]:
            choices = []
            for flags in product((False, True), repeat=4):
                z = torch.where(torch.tensor(flags).reshape(2, 2), hi, lo)
                choices.append(((z[0, 0]-z[1, 0])+sign*(z[0, 1]-z[1, 1]))/2)
            self.assertAlmostEqual(ac.contrast(lo, rows, mode, hi).item(), min(choices).item())
            self.assertAlmostEqual(ac.contrast(hi, rows, mode, lo).item(), max(choices).item())

    def test_common_change_does_not_become_directional(self):
        rows = torch.tensor([[0, 1, 0, 1]])
        x = torch.tensor([[3., 3.], [1., 1.]])
        self.assertEqual(ac.contrast(x, rows, 'interaction').item(), 0.)
        self.assertEqual(ac.contrast(x, rows, 'change').item(), 2.)
        self.assertEqual(ac.contrast(x[:, [1, 0]], rows, 'change').item(), 2.)

    def test_pair_rows_with_shuffled_storage_and_unequal_site_counts(self):
        actions = np.zeros((6, 34, 3))
        for i in range(16):
            actions[:, 2+2*i, 0] = i+1
            actions[:, 3+2*i, 0] = -i-1
        mask = np.array([[True, False, False]]*3+[[True, True, True]]*3)
        hist, site = np.nonzero(mask)
        hist, site = hist[::-1], site[::-1]
        rows, mass = ac.pair_rows(hist, site, mask, actions)
        self.assertEqual(len(rows), len(hist)*16)
        self.assertTrue(np.array_equal(site[rows[:, 0]], site[rows[:, 1]]))
        self.assertTrue(np.array_equal(hist[rows[:, 0]]//3, hist[rows[:, 1]]//3))
        for group in (0, 1):
            self.assertAlmostEqual(mass[hist[rows[:, 0]]//3 == group].sum(), .5)
        with self.assertRaises(Exception):
            ac.pair_rows(hist[hist != 0], site[hist != 0], mask, actions)
        with self.assertRaises(Exception):
            ac.pair_rows(hist[1:], site[1:], mask, actions)


if __name__ == '__main__':
    unittest.main()
