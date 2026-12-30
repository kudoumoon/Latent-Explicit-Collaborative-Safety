import unittest
import numpy as np
import torch

from experiments.E4_68K_relations.extract import project
from experiments.E4_68K_relations.joint import association, law, marginal, refresh
from experiments.E4_68K_relations.readout import pool


class Dependence(unittest.TestCase):
    def test_both_margins_and_odds(self):
        a = np.array([.001, .13, .46, .99])[:, None]
        f = np.array([.01, .26, .51, .81, .999])[None]
        for eta in [-9., -4., 0., 3., 8.]:
            p = law(f, a, eta)
            neither, fixed, active, both = np.moveaxis(p, -1, 0)
            np.testing.assert_allclose(both+fixed, f+0*a)
            np.testing.assert_allclose(both+active, a+0*f)
            np.testing.assert_allclose(neither*both/(fixed*active), np.exp(eta))
            self.assertTrue(np.all(1.-neither >= np.maximum(f, a)-1.e-12))
            self.assertTrue(np.all(np.diff(1.-neither, axis=0) > 0))

    def test_disabled_source_and_tie(self):
        a = np.array([0., .3, 1.])
        np.testing.assert_allclose(law(0., a, -1.)[..., 0], 1.-a)
        np.testing.assert_allclose(law(.5, a, 0.)[..., 0], .5*(1.-a))
        p = law(.314143, np.array([.084532, .085211]), .3)
        self.assertGreater(p[0, 0], p[1, 0])
        self.assertTrue(np.all(p[:, 0] > .5))

    def test_fit_sign(self):
        y = np.arange(12).reshape(6, 2) % 2 == 0
        x = np.ones((*y.shape, 1))
        p = np.full(y.shape, .5)
        for labels, sign in ((y, 1), (~y, -1)):
            beta, _ = association(x, p, p, y, labels)
            self.assertGreater(beta.item()*sign, 0)
        coef, _ = marginal(np.stack([y, ~y], -1).astype(float), y, True)
        self.assertGreater(coef[0], coef[1])

    def test_withdrawal_is_local(self):
        a = np.ones((4, 2, 3), bool)
        hit = np.zeros((4, 2, 2), bool)
        hit[0, 1, 1] = True
        np.testing.assert_array_equal(refresh(a, hit, np.zeros((4, 2), bool)), a)
        held = refresh(a, hit, np.ones((4, 2), bool))
        self.assertFalse(held[0, 1, 1])
        self.assertEqual(held.sum(), a.size-1)
        self.assertTrue(a.all())

    def test_null_mass_does_not_create_a_correspondence(self):
        m = torch.ones(1, 2, 4, 2)
        index = torch.full((1, 5, 2, 4), -1)
        weight = torch.zeros_like(index, dtype=torch.float32)
        index[0, 0, 1, 0], weight[0, 0, 1, 0] = 0, .25
        z = project(m, index, weight)
        self.assertTrue((z[..., 1] == .25).all())
        self.assertTrue((z[..., -2:] == 1).all())
        self.assertTrue((z[..., 2:-2] == 0).all())

    def test_only_matched_content_is_read(self):
        s = torch.zeros(1, 2)
        v = torch.tensor([[[1., -2.]]])
        m = torch.tensor([[[1., 0.], [0., 0.]]])
        torch.testing.assert_close(pool(s, v, m), torch.tensor([[1., 0.]]))
        torch.testing.assert_close(pool(s, v, m, 'sever'), torch.tensor([[-.5, 0.]]))
