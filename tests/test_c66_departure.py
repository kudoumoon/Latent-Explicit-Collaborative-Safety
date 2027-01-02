import unittest
import numpy as np

from wms.departure import archive_rows, verify


class DepartureTest(unittest.TestCase):
    def test_reuse(self):
        raw = np.ones((2, 360, 624))
        exposed, cost = archive_rows(raw, [0, 6])
        self.assertEqual(cost, 1380)
        self.assertEqual(exposed.sum(), 3120 + cost)
        self.assertFalse(exposed.flags.writeable)
        self.assertEqual(exposed[0, 7, 7], 0)
        with self.assertRaises(ValueError):
            archive_rows(raw, [0, 0])

    def test_clock(self):
        x = {12: (617, (.5, 0., 0.))}
        self.assertEqual(verify('a', (1., 0.), 0, [(-1, x), (0, x)])['t'], 0)
        self.assertIsNone(verify('b', (0., 1.), 0, [(-1, x), (0, x)]))
        self.assertIsNone(verify('a', (1., 0.), 0, [(-1, {}), (0, x)]))
        with self.assertRaises(ValueError):
            verify('a', (1., 0.), 0, [(0, x), (0, x)])

    def test_aging(self):
        # 0.137 m lateral offset is supported at age 12 ticks but not at 13.
        x = {12: (10, (.5, .137, 0.))}
        self.assertIsNone(verify('a', (1., 0.), 0, [(-1, x), (0, x)]))
        self.assertEqual(verify('a', (1., 0.), 1, [(0, x), (1, x)])['j'], 12)
        y = {13: (10, (.5, 0., 0.))}
        self.assertIsNone(verify('a', (1., 0.), 1, [(0, x), (1, y)]))
