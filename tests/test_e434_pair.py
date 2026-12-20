import unittest

from experiments.E4_29_increment.run import KEYS, bits
from experiments.E4_34_prefix.pair import toggle


class PairTests(unittest.TestCase):
    def test_history_changes_only_one_bit(self):
        twins = []
        for seed, world, side, n in KEYS:
            alt = toggle(world, side)
            other = 'right' if side == 'left' else 'left'
            self.assertNotEqual(bits(alt, side), bits(world, side))
            self.assertEqual(bits(alt, other), bits(world, other))
            self.assertEqual(toggle(alt, side), world)
            twins.append((seed, alt, side, n))
        self.assertCountEqual(twins, KEYS)
