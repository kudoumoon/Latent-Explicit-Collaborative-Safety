import unittest

import numpy as np
import torch

from experiments.E4_67C9_motion.fit_source import correct, support_flags
from experiments.E4_67C9_motion.source_content import encode, WIDTH


class SourceIntegrationTests(unittest.TestCase):
    def test_empty_content_shaped(self):
        result = encode({}, None, np.empty((0, 13, 30, 52)))
        for k, width in WIDTH.items():
            self.assertEqual(result[k].shape, (0, width))

    def test_local_vs_global(self):
        x = torch.arange(52, dtype=torch.bfloat16)[None, None, :, None]
        h = x.expand(13, 30, 52, 2048)
        z = x.expand(13, 30, 52, 32)
        mask = np.zeros((2, 13, 30, 52), dtype=np.int32)
        mask[0, :, 0, 2] = mask[1, :, 0, 28] = 1
        rows = encode({'H': h, 'Z': z}, h, mask)
        np.testing.assert_array_equal(rows['H_local'], rows['template_local'])
        np.testing.assert_array_equal(rows['H_local'], rows['H_shift'][::-1])
        self.assertFalse(np.array_equal(*rows['H_local']))
        np.testing.assert_array_equal(*rows['H_global'])

    def test_counterfactuals(self):
        n = [1, 2, 0, 1, 2]
        d = [np.eye(m, 2) for m in n]
        u = [np.arange(1., 1.+m)[:, None] for m in n]
        x = {'constant': [np.empty((m, 0)) for m in n],
             'H_local': u, 'H_shift': [a[::-1] for a in u]}
        result = correct(np.zeros((5, 2)), np.array([[1, 0], [1, 0]]), d, x)
        local = result['H_local'].scores
        roll = result['H_local_roll'].scores
        np.testing.assert_array_equal(roll, result['H_local_replace'].scores)
        np.testing.assert_array_equal(local[:2], roll[:2])
        np.testing.assert_array_equal(local[0], [0., 0.])
        np.testing.assert_array_equal(local[2, ::-1], roll[2])
        self.assertFalse(np.array_equal(roll[2], local[2]))

    def test_contrast(self):
        for n in (0, 1, 2):
            self.assertFalse(support_flags(np.ones((n, 34))).any())
        d = np.array([[0., 0., 0.], [0., 1e-13, .5]])
        np.testing.assert_array_equal(support_flags(d), [False, False, True])
