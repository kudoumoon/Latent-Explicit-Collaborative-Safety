"""Synthetic CPU tests for C22-A2, without accessing any experiment panels."""
import unittest

import numpy as np
from scipy.special import expit

from experiments.E4_67C22_segment import split as a, split_score as s


class Split(unittest.TestCase):
    def test_missing_proof_is_still_a_positive(self):
        y = np.array([[0, 1, 1, -1]])
        proof = np.zeros((1, 4, 3), bool)
        proof[0, 1, :2] = proof[0, 3, 2] = True
        target = a.classes(y, proof)
        np.testing.assert_array_equal(target, [[0, 1, 2, -1]])
        np.testing.assert_array_equal(np.minimum(target, 1), y)
        proof[0, 0, 0] = True
        with self.assertRaisesRegex(ValueError, 'proof on negative'):
            a.classes(y, proof)

    def test_gradient_with_both_pair_terms(self):
        rng = np.random.default_rng(22)
        labels = np.array([[2, 0, 1], [1, 0, 0], [0, 1, -1]])
        valid = labels >= 0
        x = rng.normal(size=(valid.sum(), 4))
        w = rng.normal(size=10)
        target = labels[valid, None] == [1, 2]
        terms = a.ll.conditional._strata(np.minimum(labels, 1), np.arange(3)[None])[0]
        pairs = (np.array([0, 2, 3, 7]), np.array([1, 1, 4, 6]), np.ones(4))
        for comparisons in [(terms, pairs), (None, None)]:
            def f(p):
                return a.objective(p, x, target, 3, *comparisons)
            loss, grad = f(w)
            self.assertTrue(np.isfinite(loss))
            delta = 1e-5
            check = [(f(w+d)[0]-f(w-d)[0])/(2*delta) for d in delta*np.eye(len(w))]
            np.testing.assert_allclose(grad, check, rtol=0, atol=1e-8)

    def test_marginal_risk_queue_and_cut(self):
        features = np.zeros((1, 3, 8))
        features[..., 7] = [8., -8., 0.]
        w = np.zeros((9, 2))
        w[-1] = [1., -1.]
        params = dict(weight=w, scales=np.array([np.zeros(8), np.ones(8)]))
        z, risk, priority = a.predict(features, params)
        self.assertEqual(risk[0, 0], risk[0, 1])
        self.assertGreater(priority[0, 0], priority[0, 1])
        np.testing.assert_allclose(expit(priority), np.exp(z[..., 0])/(1+np.exp(z).sum(-1)))
        for full, one in zip((z, risk, priority), a.predict(features[:, 1:2], params)):
            np.testing.assert_array_equal(full[:, 1:2], one)
        np.testing.assert_array_equal(a.predict(features, params, True)[0], 0.)

    def test_motion_matches_A_and_excludes_rays(self):
        actions = np.random.default_rng(14).normal(size=(2, 8, 3))
        actions[..., 1] = 0.
        actions[:, 0] = 0.
        ray = np.ones((2, 1, 6))
        np.testing.assert_array_equal(a.movement(actions), a.b.basis(actions, ray)[0])

    def test_reversal_strata_and_joint(self):
        rows = np.array([[0, 34, 1, 35], [2, 36, 3, 37]])
        score = np.zeros((2, 34))
        score.ravel()[rows] = [1, -1, -1, 1]
        proof = score > 0
        proof[1, 3] = False
        z = dict(scene=np.zeros(2, int), group=np.zeros(2, int), proof=proof[..., None])
        rec = s.by_availability(rows, dict(H=score), dict(H=proof), z, True)
        self.assertEqual(rec['reachable']['H']['joint'], 1)
        self.assertEqual(rec['missing']['H']['ordered'], 1)
        self.assertEqual(rec['missing']['H']['joint'], 0)

    def test_whitelists(self):
        self.assertTrue(set(a.DEV).isdisjoint({'label', 'proof', 'y', 'data__y', 'v3', 'scene'}))
        self.assertFalse(any(k.startswith('risk__') for k in a.TRAIN))
