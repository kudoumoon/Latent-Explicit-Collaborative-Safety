import unittest
import numpy as np
from experiments.E4_68M_relations import last_read as lr


class Last(unittest.TestCase):
    def test_post_selection(self):
        ids = np.array([0, 2])
        rows = dict(hy_rows=np.array([[2, 1, 0]]), hy_support=np.array([0]))
        t = {f'hy_{s}_hit': np.ones((3, 2, 2), bool) for s in lr.SEEDS}
        h = lr.final_hits(rows, t, ids, 'hy')
        self.assertEqual(h.sum(), 7)
        self.assertFalse(h[1, 1, 0])
        self.assertTrue(t['hy_6801_hit'].all())
        with self.assertRaises(ValueError):
            lr.final_hits(dict(rows, hy_support=np.array([.5])), t, ids, 'hy')

    def test_balanced_deltas(self):
        y = np.array([[True, True], [False, False]])
        b = np.array([[True, False], [False, True]])
        r = lr.diagnostics(y, ~y, b, ~b, np.array([0, 1]))
        self.assertEqual(r['danger']['changes'], [1, 1])
        self.assertEqual(r['contact']['components'], [0, 0])

    def test_law_applies_on_unchanged_peaks(self):
        v = np.array([[True, False]])
        h = np.array([[[True], [False]]])
        s = np.ones((1, 1, 1))
        w = np.ones(1)
        a = lr.os.sc.cs.estimate([h], s, [(w, -w/2)], 0.*v, ~v & v)
        b = lr.os.sc.cs.estimate([h], s, [(w, -2*w)], 0.*v, ~v & v)
        self.assertTrue(np.array_equal(a[1], v))
        self.assertFalse(b[1].any())
