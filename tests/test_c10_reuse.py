import unittest

import numpy as np
import torch

from experiments.E4_67C10_evidence.reuse import CELLS, LIVE, shared, transfer


class Cache(unittest.TestCase):
    def test_sources(self):
        # Target j consumes donor k's addresses. Rows have different truths.
        points = torch.tensor([[[1, 0, 3], [4, 1, 0]]], dtype=torch.uint8)
        queries = torch.tensor([[[0, 2], [1, 2]]])
        self.assertEqual(transfer(points, queries).tolist(), [[[4, 3], [4, 1]]])

    def test_permutation_and_slot_budget(self):
        x = np.zeros((2, 34, 36), np.int32)
        steps = (np.arange(12)*CELLS)[:, None] + np.arange(3)
        x[:, LIVE, :] = steps.ravel()
        x[0, 0] += 5
        x[1, LIVE, :] += 1
        x[:, ~LIVE, :] = 15
        vote = shared(x, 'four')
        self.assertTrue(np.array_equal(vote, np.stack([steps.ravel(), steps.ravel()+1])))
        y = x.copy()
        y[:, LIVE, :] = x[:, LIVE, :][:, ::-1]
        self.assertTrue(np.array_equal(shared(y, 'four'), vote))

    def test_tie(self):
        x = np.zeros((1, 34, 1), np.int32)
        x[0, LIVE, 0] = [9, 7, 4]*11
        self.assertEqual(shared(x, 'block').item(), 4)
