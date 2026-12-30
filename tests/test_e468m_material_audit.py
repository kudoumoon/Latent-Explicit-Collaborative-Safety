import unittest

import numpy as np

from experiments.E4_68M_relations import material_audit as m


class MaterialAudit(unittest.TestCase):
    def test_missing_source_not_clear(self):
        code = np.array([[2, 3], [0, 3], [0, 1]])
        alarm = np.array([[True, True], [False, False], [False, True]])
        comp = np.array([0, 0, 0])
        data = m.stats(code, code == -1, comp, -.1*alarm, np.array([True, False, True]))
        self.assertEqual(data['paired'], dict(total=2, usable=1, hit=1, hit_components=1, reversed=0))
        self.assertEqual(data['free'], dict(n=2, missing=1, alarm=0))

    def test_one_address_required(self):
        code = np.array([[2], [0], [0]])
        p = np.array([[True, False], [False, False], [False, False]]).reshape(-1, 1)
        t = dict(point_row=np.repeat(np.arange(3), 2), upper=np.where(p, -.002, .002),
                 lower=np.where(p, -.003, .0011))
        ref = np.array([[True], [False], [False]])
        self.assertEqual(m.true_pair_coverage(t, code, p, ref)['same_point_and_pair'], 2)
        self.assertEqual(m.true_pair_coverage(t, code, np.roll(p, 1, axis=0), ref)
                         ['same_point_and_pair'], 0)

    def test_shared_clock(self):
        sync = np.array([[.1, -.01]])
        extra = m.asynchronous(sync, np.array([[-.2, -.01]]), np.array([[0, 1]]))
        self.assertEqual(extra, dict(extra=1, by_code=[1, 0, 0, 0]))
        with self.assertRaisesRegex(ValueError, 'asynchronous'):
            m.asynchronous(sync, sync+.1, np.array([[0, 1]]))
