import unittest

import numpy as np
import torch

from experiments.E4_68C_future import refine as r


class Refinement(unittest.TestCase):
    def test_disagreements_are_local_equal_length_and_include_identical_queries(self):
        ids = np.array([[[0, 1], [1, 0], [0, -1], [0, 1], [-1, -1]]])
        proof = np.zeros_like(ids, bool)
        proof[0, 0, 0] = True
        x = dict(ids=ids, mask=ids >= 0, geo=np.ones((*ids.shape, 96)),
                 moves=np.array([[[1., 0.], [0., 1.], [1.000001, 0.], [1.1, 0.], [0., 0.]]]))
        x['geo'][0, 2, 0, 16] = .5
        pairs, counts = r.pair_indices(x, proof)
        self.assertEqual(counts['cells'], 1)
        self.assertEqual(counts['pairs'], 2)
        self.assertEqual(counts['identical_queries'], 1)
        np.testing.assert_array_equal(pairs[0], [[0, 3], [0, 4]])
        scores = np.array([[[.1, 0.], [0., .1], [-1., 0.], [1., 1.], [1., 1.]]])
        self.assertEqual(r.local_accuracy(scores, pairs), dict(correct=1, ties=1))
        proof[0, -1, 0] = True
        with self.assertRaisesRegex(ValueError, 'outside'):
            r.pair_indices(x, proof)

    def test_projected_probability_keeps_unknown_mass_and_zero_padding_gradient(self):
        z = torch.tensor([[1., -1., 0.], [1., 1., 1.]], dtype=torch.double, requires_grad=True)
        q = torch.tensor([[1., .5], [0., 0.]], dtype=torch.double)
        logit = r.overlap_logits(z, q, torch.tensor([True, False]))
        expected = (z[0].softmax(0)[:2]*q[0]).sum()
        torch.testing.assert_close(logit[0].sigmoid(), expected)
        logit.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[1].abs().sum(), 0.)
        self.assertLess(z.grad[0, -1], 0.)

    def test_difference_gradient_and_empty_comparisons(self):
        v = torch.zeros((2, 2, 1), dtype=torch.double, requires_grad=True)
        y = torch.zeros_like(v, dtype=torch.bool)
        y[0, 0] = True
        yes = torch.ones_like(y)
        empty = torch.empty((0, 2), dtype=torch.long)
        pairs = [torch.tensor([[0, 1]]), empty]
        total, _ = r.objective(v, y, yes, pairs, True)
        plain, _ = r.objective(v, y, yes, pairs, False)
        delta, = torch.autograd.grad(total-plain, v)
        self.assertLess(delta[0, 0], 0)
        self.assertGreater(delta[0, 1], 0)
        self.assertEqual(delta[1].abs().sum(), 0)
        no_pairs, _ = r.objective(v, y, yes, [empty, empty], True)
        torch.testing.assert_close(no_pairs, plain)

    def test_shared_source_camera_and_geometry_exclusion(self):
        ids = np.array([[[4, 7], [7, 4]]])
        x = dict(keys=['test'], mask=ids >= 0, slots=np.array([3]), ids=ids,
                 index=np.array([[[1, 2], [2, 1]]]), geo=np.ones((*ids.shape, 96)))
        r.verify_grid(x)
        x['geo'][0, 0, 0, 0] = 10.
        with self.assertRaisesRegex(ValueError, 'camera'):
            r.verify_grid(x)
        x['geo'][0, 1, 1, 0] = 10.
        x['geo'][0, ..., 16:] = .25
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(665)
            model = r.RayReader(geo_only=True).double()
            h = torch.randn(1, 3, 2, 2048, dtype=torch.double)
            data = {k: torch.as_tensor(x[k]) for k in ('geo', 'index', 'mask')}
            old = model(h=h, **data)
            torch.testing.assert_close(old[:, 0], old[:, 1].flip(-1))
            torch.testing.assert_close(old, model(h=h+1., **data))
            data['geo'][0, 0, 0, 16:] = .75
            self.assertGreater(model(h=h, **data)[0, 0, 0], old[0, 0, 0])

    def test_frozen_budget_preserves_ties_and_stop_exclusion(self):
        p = np.zeros((1, 34, 1))
        p[0, 1] = np.nan
        queue, ties = r.layer.schedule(p)
        self.assertTrue(ties[0, 0])
        np.testing.assert_array_equal(np.flatnonzero(queue[0]), [0, 2, 3, 4])


if __name__ == '__main__':
    unittest.main()
