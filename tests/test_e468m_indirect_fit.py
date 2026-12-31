import unittest

import numpy as np

from experiments.E4_68M_relations.indirect_fit import square_distances, solve_fold


class IndirectFit(unittest.TestCase):
    def test_unseen_samples_do_not_change_fit_or_scores(self):
        x = np.arange(16.).reshape(8,2)
        train = np.array([1,3,4,5])
        test = np.array([0,2])
        y = np.array([0,1,1,0])
        def measure(z):
            return solve_fold({'x':square_distances(z)},['x'],y,train,test)
        original = measure(x)
        x[6:] += 1234.
        for a,b in zip(original, measure(x), strict=True):
            np.testing.assert_allclose(a,b)
        for a,b in zip(original[:2], measure(x*3.)[:2], strict=True):
            np.testing.assert_allclose(a,b)
        expected = ((x[:,None]-x[None])**2).sum(-1)
        np.testing.assert_allclose(square_distances(x), expected)

    def test_rank_association_and_overlap(self):
        d = {'x':square_distances(np.repeat([[1.],[0.]],3,axis=0))}
        tr,te = np.array([0,1,3,4]),np.array([2,5])
        y = np.array([1,1,0,0])
        score = solve_fold(d,['x'],y,tr,te)[0]
        self.assertGreater(score[0],score[1])
        with self.assertRaises(ValueError):
            solve_fold(d,['x'],y,tr,tr)
