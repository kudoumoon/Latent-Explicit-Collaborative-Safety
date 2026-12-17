import unittest
from experiments.E4_18_denoise import protocol as p


class TestProtocol(unittest.TestCase):
    def test_separation(self):
        rows = p.pin(p.SOURCE.read_bytes())
        w, q = p.index(rows)
        self.assertEqual((len(w), len(q)), (48, 192))
        self.assertTrue(all('target' not in row and 'reference' not in row for row in rows))
        with self.assertRaises(ValueError):
            p.index(rows[:-1]+rows[:1])
        with self.assertRaises(ValueError):
            p.pin(b'[]')

    def test_clock_order(self):
        for seed in p.SEEDS:
            self.assertEqual(p.order(seed, 0), p.order(seed, 1)[::-1])
        for i, t in enumerate(p.STEPS):
            r = 1-i/4
            self.assertAlmostEqual(1000*5*r/(1+4*r), t)
