import unittest

from experiments.E4_03_spin import run


class SpinTests(unittest.TestCase):
    def test_fixture(self):
        a, b = (run.evaluate(111, -1, sign) for sign in (-1, 1))
        self.assertEqual(a['depth'], b['depth'])
        for row in (a, b):
            self.assertEqual(row['estimate']['spin'], row['sign'])
            self.assertLessEqual(row['estimate']['bytes'], 128*1024)
            self.assertEqual(row['estimate']['predictions']['-1']['depth'], 'UNKNOWN')
            self.assertEqual(row['truth']['1']['label'], 'FREE')

    def test_true_sweep(self):
        for side in [-1, 1]:
            self.assertEqual(run.truth(side, -1, side)['label'], 'FREE')
            self.assertEqual(run.truth(side, 1, side)['label'], 'PENETRATION')
