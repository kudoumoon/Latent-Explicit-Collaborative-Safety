import unittest

import numpy as np

from experiments.E4_67C7C_relations.panel import addresses, render, setup


class TestHeight(unittest.TestCase):
    def test_physics_and_registration(self):
        w = setup(0)
        tall, short, a, b = render(w, 4, 'static')
        self.assertGreater(np.count_nonzero(a != b), 0)
        self.assertTrue(np.array_equal(tall[240:], short[240:]))
        self.assertEqual(addresses(w, a), addresses(w, b))
        self.assertTrue(np.array_equal(render(w, 4, 'color0')[3], b))
        self.assertFalse(np.array_equal(render(w, 4, 'color0')[1], short))
