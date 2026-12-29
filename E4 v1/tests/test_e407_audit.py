import unittest

from experiments.E4_07_paths.audit import projection_identity, TARGETS


class TestProjection(unittest.TestCase):
    def test_signed_dot_and_zero(self):
        for dot, d, p, residual in [(0., 0., None, 1.), (-2., 2., -.5, 3.)]:
            item = dict(dot=dot, donor_diff=d, p=p, to_donor_diff=residual)
            row = dict(delta={k: dict(diff=1.) for k in TARGETS},
                       projection={k: item for k in TARGETS})
            projection_identity(row)
            item['dot'] += 1.
            with self.assertRaises(ValueError):
                projection_identity(row)
