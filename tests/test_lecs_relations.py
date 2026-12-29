"""Finite witnesses for the internal T1 note. These are proofs by example, not user trials."""
from fractions import Fraction
from itertools import product
import unittest


class Relations(unittest.TestCase):

    def test_penetration_quantifier_order(self):
        possible = ((True, False), (False, True))
        self.assertTrue(all(any(w) for w in possible))
        self.assertFalse(any(all(at_time) for at_time in zip(*possible)))

    def test_uninformative_randomized_binary_declaration(self):
        # Identical observable laws give the same rejection probability q in both worlds.
        for i, j in product(range(21), repeat=2):
            p, q = Fraction(i, 20), Fraction(j, 20)
            self.assertGreaterEqual(p * (1 - q) + (1 - p) * q, min(p, 1 - p))

    def test_history_plus_action_cannot_reverse(self):
        for h, g, a, b in product(range(-2, 3), repeat=4):
            self.assertFalse(h + a > h + b and g + a < g + b)
        self.assertTrue(1 * 1 > 1 * -1 and -1 * 1 < -1 * -1)

    def test_complements_and_substitutes(self):
        # Two disjoint halves certify the path only together. Duplicate witnesses
        # each have zero leave-one-out value in the full set.
        full = 0b11
        value = lambda mask: int(mask == full)
        self.assertGreater(value(1 | 2) - value(1), value(2) - value(0))
        self.assertEqual(value(full | full) - value(full), 0)
        self.assertEqual(value(full) - value(0), 1)

    def test_clock_and_margin_counterexample(self):
        # Positive squared radius is insufficient when uncertainty exceeds radius.
        self.assertTrue(0 < (199 - 201) ** 2)
        self.assertFalse(0 + 201 < 199)
        speed, delay_ms, decel = 600, 250, 1200
        worst = speed * Fraction(delay_ms, 1000) + Fraction(speed**2, 2 * decel)
        self.assertEqual(worst, 300)
