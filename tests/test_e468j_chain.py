import unittest
import torch

from experiments.E4_68J_evidence.relation import reduce_risk, objective


class Chain(unittest.TestCase):
    def test_identifies_source_update(self):
        f = torch.tensor([3., -3., -30., 40.], requires_grad=True)
        m = torch.tensor([-2., 2., -30., -30.], requires_grad=True)
        joint = reduce_risk(f, m, 'chain')
        torch.testing.assert_close(joint.sigmoid(), f.sigmoid() + (1-f.sigmoid())*m.sigmoid())
        joint.sum().backward()
        self.assertTrue((m.grad > 0).all())
        torch.testing.assert_close(reduce_risk(f, m, 'maskmax'), torch.maximum(f, m))

    def test_mask_only_affects_auxiliary(self):
        risk = torch.randn(3, 2, requires_grad=True)
        votes = torch.randn(3, 2, 1)
        output = (risk, votes.unsqueeze(-1), votes, torch.randn(3, 2, 1, 4), risk, votes,
                  risk, risk+1)
        owner = torch.zeros(3, 2, 2)
        owner[0, 0, 0] = 1.
        labels = (owner.amax(-1), output[1] > 0., votes > 0., output[3] > 0., owner)
        old, _ = objective(output, labels, 'chain')
        owner[0, 0, 1] = 1.
        new, _ = objective(output, labels, 'chain')
        torch.testing.assert_close(old, new)
        new.backward()
        self.assertTrue(torch.isfinite(risk.grad).all())

    def test_frozen_rule_and_paid_guard(self):
        import numpy as np
        from experiments.E4_68J_evidence.chain_score import assemble
        f = np.array([.4, .8, .2])[None, None].repeat(3, 0)
        x = dict(fixed=f, active=f*.8, risk=f)
        support = np.array([[True, False, False]])
        y = assemble(x, np.full((1, 3), -20.), support, True, True)
        self.assertTrue((y['risk'] > f[0]).all())
        self.assertTrue((y['paid'][:, 0, 0] < .5).all())
        self.assertTrue((y['guard'][:, 0, :2]).all())
