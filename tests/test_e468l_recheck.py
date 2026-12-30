import unittest

from experiments.E4_68L_evidence.controlled import observe
from experiments.E4_68L_evidence.recheck import join, indistinguishable


class Checks(unittest.TestCase):
    def test_partial_identification(self):
        rows = [dict(index=i, action='a', danger=not bool(i)) for i in (0, 1)]
        packets = [dict(first=observe(world, 'A', 'visible'),
                        next_scan=observe(world, 'B', 'visible')['current']) for world in ('A', 'AB')]
        self.assertEqual(indistinguishable(rows, packets, 'first')['min_errors'], 1)
        self.assertEqual(indistinguishable(rows, packets, 'both')['min_errors'], 0)

    def test_no_duplicate_or_lookahead(self):
        p, q = (observe('A', r, 'visible') for r in ('A', 'B'))
        self.assertEqual(join(p, q)['current']['B'], q['current']['B'])
        with self.assertRaises(ValueError):
            join(p, p)
        with self.assertRaises(ValueError):
            join(p, dict(q, current_s=4.0))
