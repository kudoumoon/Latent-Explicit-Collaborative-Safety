import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import transfer as t


class TransferTest(unittest.TestCase):
    def test_selection(self):
        pose = np.tile(np.eye(4), (195, 49, 1, 1))
        pose[0, 23, 0, 3] = 1.
        pose[39:72, 24, 0, 3] = 1.e-6
        ok = t.eligible(pose)
        self.assertEqual(ok.sum(), 162)
        fold = np.arange(195) % 4
        batches = list(t.batches_for(fold, ok))
        self.assertEqual([len(b) for b in batches[:7]], [6]*6 + [3])
        self.assertTrue(all(len(np.unique(fold[b])) == 1 for b in batches[7:]))
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.flatnonzero(ok))

    def test_quiet_unresolved_and_positive(self):
        a = np.array([[False, True], [False, True]])
        b = np.array([[False, False], [True, False]])
        seen = np.array([False, True])
        np.testing.assert_array_equal(t.screen(a, b, seen), [[0, 1], [1, 1]])
        with self.assertRaises(ValueError):
            t.screen(a, b, ~seen)

    def test_calibration(self):
        peak = torch.tensor([[.25, .5]])
        law = dict(weight=torch.tensor([[8.]], dtype=torch.float64),
                   bias=torch.tensor([-2.], dtype=torch.float64))
        torch.testing.assert_close(t.calibrated(peak, law), torch.tensor([[.5, .8807971]]))
