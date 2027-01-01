import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import material_relation as mr
from tests import test_e468m_aligned_consequence as alignment_test


class MaterialRelation(unittest.TestCase):
    def setUp(self):
        helper = alignment_test.Alignment()
        helper.setUp()
        self.theta, self.base = helper.theta, helper.args
        gen = torch.Generator().manual_seed(6848)
        self.error = .2 * torch.randn(4, 3, 3, generator=gen, dtype=torch.double)
        self.args = (*self.base, self.error, (2, 2))

    def test_all_ordered_pairs_and_variance_decomposition(self):
        terms = mr.material_terms(self.error, (1, 3))
        values = []
        for block in (self.error[:1], self.error[1:]):
            pairs = block[:, None] - block[None]
            values.append(pairs.square().sum(-1).mean() / (2 * .2**2))
        torch.testing.assert_close(terms['relative'], sum(values)/2)
        torch.testing.assert_close(terms['absolute'], terms['relative']+terms['centroid'])
        self.assertNotEqual(terms['absolute'].item(),
                            (self.error/.2).square().sum(-1).mean().item())

    def test_independent_translation_at_every_stamp(self):
        shift = self.error[::2].repeat_interleave(2, 0)
        terms = mr.material_terms(shift, (2, 2))
        self.assertEqual(terms['relative'].item(), 0.)
        torch.testing.assert_close(terms['absolute'], terms['centroid'])
        before = mr.material_terms(self.error, (2, 2))
        after = mr.material_terms(self.error + shift, (2, 2))
        torch.testing.assert_close(before['relative'], after['relative'])
        self.assertNotEqual(before['centroid'].item(), after['centroid'].item())

    def test_opposite_displacements_of_collinear_points(self):
        err = torch.zeros_like(self.error)
        err[0, 0, 0], err[1, 0, 0] = .2, -.2
        terms = mr.material_terms(err, (2, 2))
        self.assertAlmostEqual(terms['relative'].item(), 1./6)
        self.assertEqual(terms['centroid'].item(), 0.)

    def test_f3_group_isolation(self):
        mask = np.array([[True, False]]*3+[[True, True]]*3)
        fold = np.repeat([0, 1], 3)
        groups = np.repeat([3, 8], 3)
        mr.validate_groups(mask, groups, fold)
        with self.assertRaisesRegex(ValueError, 'component crosses folds'):
            mr.validate_groups(mask, np.zeros_like(groups), fold)
        for bad in (np.roll(mask, 1, axis=0), np.zeros_like(mask), mask[:-1]):
            with self.assertRaises(ValueError):
                mr.validate_groups(bad, groups, fold)
        for lengths in ((2, 1), (0, 4), ()):
            with self.assertRaisesRegex(ValueError, 'material groups'):
                mr.material_terms(self.error, lengths)

    def test_joint_replay_and_auxiliary_gradients(self):
        baseline, _ = mr.al.loss(self.theta, *self.base, 'joint')
        joint, report = mr.loss(self.theta, *self.args, 'joint')
        self.assertEqual(joint.item(), baseline.item())
        self.assertEqual(report[3].item(), 0.)
        x, delta, valid = self.base[:3]
        p = (x @ self.theta).masked_fill(~valid, -torch.inf).softmax(-1)
        error = (p[..., None]*delta).sum(-2)-self.error
        for mode, expected in mr.material_terms(error, (2, 2)).items():
            value, parts = mr.loss(self.theta, *self.args, mode)
            torch.testing.assert_close(value, baseline+expected)
            torch.testing.assert_close(parts[3], expected)
            self.assertTrue(torch.autograd.gradcheck(
                lambda w: mr.loss(w, *self.args, mode)[0], self.theta))

    def test_replay_does_not_warm_start_new_fit(self):
        theta, path, n = mr.learn(self.theta.detach(), self.args, 'joint')
        self.assertEqual((n, path.shape), (0, (1, 6)))
        self.assertTrue(torch.equal(theta, self.theta))
        theta, path, n = mr.learn(self.theta.detach(), self.args, 'relative')
        initial = mr.loss(torch.zeros_like(theta), *self.args, 'relative')[0]
        self.assertAlmostEqual(path[0, 0], initial.item())
        self.assertTrue(0 < n <= mr.OPT['max_iter'])
        self.assertLess(path[-1, 0], path[0, 0])
        self.assertAlmostEqual(path[-1, 0], mr.loss(theta, *self.args, 'relative')[0].item())


if __name__ == '__main__':
    unittest.main()
