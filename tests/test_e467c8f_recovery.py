"""A common but nonuniform gap cannot be cancelled across two pooled histories."""
import unittest
import numpy as np

from experiments.E4_67C8F_sources.run import common_reference
from experiments.E4_67C8F_sources.gap import exchange


class RestoreTests(unittest.TestCase):
    def test_common_reference(self):
        h = np.zeros((390, 8))
        d = np.zeros((34, 390, 8), dtype=np.int16)
        d[:, :2, 1] = 1
        d[1] = 0
        h[0, 1] = np.log(2.)
        old = dict(d=d, cam=np.zeros_like(h), bias=np.zeros(34), h=h)
        new = dict(old, h=h.copy())
        new['h'][0, 0] = np.log(2.)
        anchor, recovered = common_reference(old, new, [0])
        actual = exchange(old, new, [0], np.zeros(390, bool))
        np.testing.assert_allclose(anchor, np.log(3/2), atol=1e-10)
        np.testing.assert_allclose(recovered, np.log(5/3), atol=1e-10)
        np.testing.assert_allclose(recovered, np.subtract(actual['delta'], actual['all']['drop']))
