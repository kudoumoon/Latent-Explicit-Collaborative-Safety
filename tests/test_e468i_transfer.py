import unittest
import numpy as np

from experiments.E4_68I_convergence.transfer import policies


class FixedSupportTransfer(unittest.TestCase):
    def test_extra_not_visible_to_primary(self):
        blank = np.zeros(3, bool)
        arms = policies({'sphere': blank}, {'sphere': np.array([True, True, False])},
                        dict(g4=np.array([True, False, False]), static=blank, before=blank,
                             measured=~np.array([True, True, False]), static_measured=blank))
        self.assertEqual(arms['measured_sphere'].tolist(), [False, False, True])
        self.assertEqual(arms['measured_paid_sphere'].tolist(), [True, False, True])
        self.assertEqual(arms['measured_direct'].tolist(), [True]*3)
