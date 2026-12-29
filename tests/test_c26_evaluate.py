import unittest

import numpy as np
import torch

from experiments.E4_67C26_update import evaluate as e


class PrefixReplay(unittest.TestCase):
    def test_recompose(self):
        torch.manual_seed(432)
        bank = torch.randn(2,3,9,34,dtype=torch.float64)
        flags = torch.rand(2,3,9) > .5
        with torch.no_grad():
            for tag in e.ARMS:
                model = e.s.Prefix(tag.startswith('prefix')).double()
                arm = tag.split('_')[1]
                x = {}
                for v in (0,1):
                    outputs = model(bank, torch.full_like(flags, bool(v)), arm)
                    for name, t in zip(('source','global'), outputs[2:]):
                        x[f'{tag}_{v}_{name}'] = t.numpy()
                r, a = e.assemble(x, tag, flags.numpy())
                expected = model(bank, flags, arm)
                np.testing.assert_allclose(r, expected[0], atol=1e-12)
                np.testing.assert_allclose(a, expected[1], atol=1e-12)
                # Paid block 4, .6 prefix. All other replies and .8 are inaccessible.
                perturbed = ~flags
                perturbed[:,:2,4] = flags[:,:2,4]
                u, b = e.assemble(x, tag, perturbed.numpy())
                for p,q in ((r,u),(a,b)):
                    np.testing.assert_array_equal(p[:,:2,5], q[:,:2,5])
                    np.testing.assert_array_equal(p[:,:,0], q[:,:,0])

    def test_budget_and_posterior(self):
        use = e.budget(np.array([3.,1.,4.,1.]),np.array([True,True,False,True]),2)
        self.assertEqual(use.tolist(), [True,True,False,False])
        p, q = torch.linspace(-5.,5.,10).double(), torch.linspace(5.,-5.,10).double()
        np.testing.assert_allclose(e.formula(p.sigmoid().numpy(),q.sigmoid().numpy()),
                                   e.s.fit.posterior(p,q).sigmoid())
