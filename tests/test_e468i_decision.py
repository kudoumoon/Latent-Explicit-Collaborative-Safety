import unittest
from experiments.E4_68I_convergence.decision import alternate, outcomes


class Arbitration(unittest.TestCase):
    def test_unique(self):
        self.assertEqual(alternate([2, 3, 1, 4], [2, 4, 1, 3]), [2, 4, 3, 1])
        with self.assertRaises(ValueError):
            alternate([2, 3], [2, 2])

    def test_undecided_is_not_rejection(self):
        result = outcomes(['UNKNOWN', 'PASS', 'REJECT'], ['CONTACT', 'FREE', 'PENETRATION'])
        self.assertEqual((result['contact_reject'], result['pending_contact'], result['free_pass']),
                         (0, 1, 1))
