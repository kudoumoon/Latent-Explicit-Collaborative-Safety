import unittest
import numpy as np
from experiments.E4_68I_convergence import angles as a


class Angles(unittest.TestCase):
    def test_rim_and_corner(self):
        for x, y, z, tag in [(1, 1, 0, 'behind'), (0, 1, 1, 'border'), (1, 1, 1, 'inside'),
                             (-1, 360, 1, 'left+below'), (624, 2, 1, 'right'),
                             (622, 358, 1, 'inside'), (623, 359, 1, 'border')]:
            self.assertEqual(a.project(np.array([x, y, z]), np.eye(3))[0], tag)

    def test_combined_reasons(self):
        self.assertEqual(a.reason(['behind']*49), 'never_in_front')
        self.assertEqual(a.reason(['pass']*49), 'pass_only')
        self.assertEqual(a.reason(['behind', 'right+above']), 'behind+horizontal+vertical')
        self.assertEqual(a.reason(['left', 'right']), 'horizontal')
