import unittest
import numpy as np
import torch
from experiments.E4_68L_evidence.nested import PAIRS, training, compact


class TestNested(unittest.TestCase):
    def test_exclusion(self):
        ids = np.arange(39)
        self.assertEqual(len(PAIRS), 6)
        for outer in range(4):
            count = np.zeros(39)
            for split in PAIRS:
                if outer not in split:
                    continue
                t = training(split)
                inner = next(k for k in split if k != outer)
                self.assertEqual(list(t), list(ids[(ids//3%4 != outer) & (ids//3%4 != inner)]))
                count[ids//3%4 == inner] += 1
            np.testing.assert_array_equal(count, ids//3%4 != outer)

    def test_local_index(self):
        q = torch.zeros(1, 34, 7800)
        vote = q.clone()
        vote[:, :, -1] = 1
        data = dict(site=q, vote=vote, pair=q, risk=q[..., 0], mass=q[:, 0],
                    lift=q[:, :, None].expand(-1, -1, 4, -1))
        out = compact(data, q[:, 0].bool(), torch.tensor([[0, 8, 10, 1559]]))
        np.testing.assert_array_equal(out['vote'][0, 0], [0, 0, 0, 1])
        self.assertEqual(out['pooled'].shape, (1, 34, 16))
        self.assertFalse(out['pooled'].any())
