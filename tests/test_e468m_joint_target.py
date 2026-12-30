from types import SimpleNamespace
import unittest

import torch

from experiments.E4_68M_relations import joint_target as joint, signature_fit


def direct_four_state(bank, weights, labels):
    """Independent enumeration of the four outcomes. No XOR decomposition."""
    pieces = []
    for h in range(len(weights)):
        for site in range(weights.shape[1]):
            ok = bank.available[h, site]
            bits = bank.gap[h, :, site, ok] < -.001
            y = labels[h, :, site]
            p = weights[h, site, ok]
            use = [i for i in range(len(y)) if y[i] >= 0 and bits[i].any() and not bits[i].all()]
            k = len(use)
            if k == 1:
                i = use[0]
                pieces.append((p[bits[i]].sum()-y[i]).square())
            elif k > 1:
                for pos, i in enumerate(use):
                    for j in use[pos+1:]:
                        outcome = 2*bits[i].long() + bits[j].long()
                        q = torch.stack([p[outcome == u].sum() for u in range(4)])
                        truth = torch.arange(4) == 2*y[i]+y[j]
                        pieces.append((q-truth.float()).square().sum()/(k-1))
    count = ((labels >= 0) & ((bank.gap < -.001) & bank.available[:, None]).any(-1)
             & ((bank.gap >= -.001) & bank.available[:, None]).any(-1)).sum()
    return torch.stack(pieces).sum()/count


class JointTarget(unittest.TestCase):
    def test_four_classes_and_logits_gradient(self):
        rng = torch.Generator().manual_seed(319)
        b, a, n, p = 3, 7, 8, 5
        gap = torch.randn(b, a, n, p, generator=rng)
        gap[0, 0, 1] = -.001
        available = torch.rand(b, n, p, generator=rng) > .2
        available[:, :, 0] = True
        label = torch.randint(-1, 2, (b, a, n), generator=rng, dtype=torch.int8)
        label[:, :, 0] = -1
        bank = SimpleNamespace(gap=gap, available=available)
        logits = torch.randn(b, n, p, generator=rng, requires_grad=True)
        weights = logits.masked_fill(~available, -torch.inf).softmax(-1)
        loss, count, pos = joint.objective(bank, weights, label)
        base, n_base, pos_base = signature_fit.objective(bank, weights, label)
        self.assertEqual((int(count), int(pos)), (int(n_base), int(pos_base)))
        self.assertGreater(loss.item(), base.item())
        self.assertEqual(loss.dtype, torch.float32)
        ref = direct_four_state(bank, weights, label)
        torch.testing.assert_close(loss, ref)
        actual = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        expected = torch.autograd.grad(ref, logits)[0]
        torch.testing.assert_close(actual, expected, rtol=2.e-5, atol=1.e-7)
        self.assertFalse(actual[~available].any())
        self.assertFalse(actual[:, 0].any())

    def test_same_marginals_different_joint_and_unreachable_label(self):
        gap = torch.tensor([[[[1., 1., -1., -1.]], [[1., -1., 1., -1.]]]])
        bank = SimpleNamespace(gap=gap, available=torch.ones(1, 1, 4, dtype=torch.bool))
        label = torch.tensor([[[1], [0]]])
        for weights, expected in [([.5, 0., 0., .5], .75), ([0., .5, .5, 0.], .25)]:
            w = torch.tensor([[weights]])
            self.assertEqual(signature_fit.objective(bank, w, label)[0].item(), .25)
            loss, count, pos = joint.objective(bank, w, label)
            self.assertEqual((float(loss), int(count), int(pos)), (expected, 2, 1))
        bank.available[..., 1:3] = False
        w = torch.tensor([[[.5, 0., 0., .5]]])
        self.assertEqual(joint.objective(bank, w, label)[0].item(), .75)

    def test_single_disagreement_and_empty_sites(self):
        bank = SimpleNamespace(gap=torch.tensor([[[[-1., 1.], [-1., 1.], [-1., 1.]],
                                                  [[-1., -1.], [1., -1.], [-1., 1.]]]]),
                               available=torch.tensor([[[True, True], [True, False], [True, True]]]))
        y = torch.tensor([[[1, 0, -1], [0, 1, -1]]])
        w = torch.tensor([[[.25, .75], [1., 0.], [.25, .75]]], requires_grad=True)
        result = joint.objective(bank, w, y)
        self.assertEqual(tuple(t.item() for t in result), (.5625, 1, 1))
        result[0].backward()
        self.assertTrue(torch.equal(w.grad, torch.tensor([[[-1.5, 0.], [0., 0.], [0., 0.]]])))
        with self.assertRaisesRegex(ValueError, 'no supervised disagreements'):
            joint.objective(bank, w, -torch.ones_like(y))
        with self.assertRaisesRegex(ValueError, 'FP32'):
            joint.objective(bank, w.half(), y)

    def test_variable_k_and_action_permutation(self):
        # Equal bits give constant XOR, so the joint loss is exactly the marginal
        # despite two sites with different numbers of eligible pairs.
        gap = torch.tensor([[[[-1., 1.], [-1., 1.]]]]).repeat(1, 5, 1, 1)
        bank = SimpleNamespace(gap=gap, available=torch.ones(1, 2, 2, dtype=torch.bool))
        weights = torch.tensor([[[.75, .25], [.25, .75]]])
        y = torch.tensor([[[1, 1], [1, -1], [-1, 1], [1, 1], [-1, 1]]])
        result = joint.objective(bank, weights, y)
        torch.testing.assert_close(result, signature_fit.objective(bank, weights, y))
        self.assertEqual(tuple(int(x) for x in result[1:]), (7, 7))
        perm = [4, 2, 1, 3, 0]
        bank.gap = gap[:, perm]
        torch.testing.assert_close(joint.objective(bank, weights, y[:, perm]), result)
