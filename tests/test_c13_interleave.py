import unittest
import numpy as np
from experiments.E4_67C13_applicability.interleave import mix, mv


class TestMix(unittest.TestCase):
    def test_overlap_and_order(self):
        a = (np.arange(12)[:, None]*mv.CELLS+np.arange(12)).reshape(1, 144)
        b = a+20
        np.testing.assert_array_equal(mix(a, a)[0], a)
        out, source = mix(a, b)
        self.assertEqual(int(source.sum()), 72)
        np.testing.assert_array_equal(out[0, :4], [0, 20, 1, 21])
        np.testing.assert_array_equal(mix(b, a)[0][0, :4], [20, 0, 21, 1])
        b[0, 0] = 0
        out, _ = mix(a, b)
        np.testing.assert_array_equal(out[0, :4], [0, 1, 21, 2])
        self.assertEqual(len(set(out[0])), 144)
