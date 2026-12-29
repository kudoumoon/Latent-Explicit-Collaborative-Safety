import unittest
import numpy as np
import torch
from experiments.E4_68G_relations.likelihood import empirical, classes, fit


class TestLikelihood(unittest.TestCase):
    def test_classes_and_unobserved_strata(self):
        r = classes(torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1]))
        self.assertEqual(r.tolist(), [0, 1, 2, 3])
        y = torch.tensor([[0., 1.]])
        proxy = torch.zeros(1, 2, 2, dtype=torch.long)
        pdf = empirical(proxy, r.reshape_as(proxy), y)
        self.assertTrue((pdf[0, :2] > pdf[4, :2]).all())
        self.assertTrue((pdf[1:4] == .25).all())
        self.assertTrue((pdf.sum(-1) == 1).all())

    def test_predict_both_states_without_evaluation_labels(self):
        x = torch.ones(3, 2, 2, 5)
        proxy = torch.zeros(3, 2, 2, dtype=torch.long)
        y = torch.tensor([[1., 0.],[0., 1.]])
        reply = y.long().unsqueeze(-1).expand(-1, -1, 2)
        p, _ = fit(x, proxy, reply, y, [0, 1], [2], 'cpu')
        self.assertEqual(p.shape, (1, 2, 2, 2, 4))
        self.assertTrue(np.all(p[..., 0, 0] > p[..., 1, 0]))
