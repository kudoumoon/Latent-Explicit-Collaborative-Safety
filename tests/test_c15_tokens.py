import unittest
import numpy as np
from experiments.E4_67C15_sources.tokens import layout


class TokenTest(unittest.TestCase):
    def test_order(self):
        selected = np.tile(np.arange(1548, 1560), 12)+np.repeat(np.arange(12)*1560, 12)
        s, r, c = layout(selected)
        np.testing.assert_array_equal((s*30+r)*52+c, selected)
        self.assertEqual(c.max(), 51)
        selected[0] = selected[1]
        with self.assertRaises(ValueError):
            layout(selected)
