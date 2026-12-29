"""Replay must not interchange the historical bit with the identical OFF future."""
import unittest

from scripts.check_e444 import check_score
from scripts.check_e449 import stripe_counts


class ReplayTest(unittest.TestCase):
    def test_off_truth_and_direction(self):
        row = dict(p=.25, bit=0, mse_off=.5, mse_on=.25, pixels=7,
                   per_frame=[.5]*17, accuracy=0., first=.5, mse=.5, future_mse=.5)
        self.assertEqual(check_score(row, 7), .25)
        for bad in (dict(bit=1), dict(p=-.25), dict(accuracy=1), dict(mse=float("nan")),
                    dict(per_frame=[.5]*16), dict(pixels=8)):
            with self.assertRaises(ValueError):
                check_score({**row, **bad}, 7)

    def test_peak_support(self):
        empty = [[0, 0, 0]] * 7
        times = empty + [[2, 1, 4], [3, 2, 4], [2, 1, 4]] + empty
        self.assertEqual(stripe_counts(times),
                         dict(total=3360, proposal=3360, band=3840, band_proposed=1440))
        for bad in (times[:-1], [[1, 1, 1]]+times[1:], times[:8]+[[4, 5, 6]]+times[9:]):
            with self.assertRaises(ValueError):
                stripe_counts(bad)


if __name__ == "__main__":
    unittest.main()
