import unittest

import numpy as np

from experiments.E4_68M_relations import surface_pair as s


class TestPair(unittest.TestCase):
    def test_point_archive_has_exactly_one_arm(self):
        archive = {f'stable_{arm}_point_{k}': np.full((3, 39, 34), float(arm == 'hy'))
                   for arm in s.sc.rs.ARMS for k in s.sc.READS}
        for arm in s.sc.rs.ARMS:
            row = s.sc.archived(archive, 'stable', 'point', arm=arm)
            self.assertTrue((row['risk'] == int(arm == 'hy')).all())

    def test_truth_table(self):
        a, b = np.array([0, 1]*3), np.repeat([-1, 0, 1], 2)
        y, code = s.combine(a, b)
        np.testing.assert_equal(y, [0, 1, 0, 1, 1, 1])
        np.testing.assert_equal(code, [4, 5, 0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, 'alert states'):
            s.combine(b, a)

    def test_do_not_report_unresolved_as_decisive_surface(self):
        panel = dict(code=np.array([[2, 2, 2, 0, 1]]))
        p = np.array([[1, 0, 1, 0, 0]])
        q = np.array([[-1, 1, 1, 1, 1]])
        base = dict(risk=p, only=p, removed=p*0)
        face = dict(risk=q, only=q, removed=np.array([[-1, 0, 1, 1, 1]]))
        join = {k: s.combine(base[k], face[k])[0] for k in base}
        summary = s.report(panel, 'activity', base, face, join, s.combine(p, q)[1])
        self.assertEqual(summary['point_decisive'], [[0, 0]])
        self.assertEqual(summary['new_decisive'], [[0, 1]])
        self.assertEqual(summary['lost_dependence'], [[0, 2]])
        self.assertEqual(summary['new_legal'], [[0, 3]])
        self.assertEqual(summary['new_other'], [])
        self.assertEqual(summary['unresolved_alert'], [[0, 0]])
