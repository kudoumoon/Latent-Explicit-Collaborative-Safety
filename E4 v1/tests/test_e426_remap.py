import unittest

import numpy as np

from experiments.E4_26_remap.scene import camera, panel, PAIRS, SIGNS


class RemapTest(unittest.TestCase):
    def test_camera_reference_and_signs(self):
        for s in SIGNS:
            for d in (32, 44, 56):
                v, c = camera(s, d, 'write')
                self.assertEqual(c, [0, 18, 9, 27 if s == 1 else 36])
                np.testing.assert_allclose(-v[:, 0, 3]/.4, [-s*d/100]*3+[0])
                np.testing.assert_allclose(-v[:, 2, 3]/.4, [0, -1.05, 0, 0])
                for mode, direction in [('right', 1), ('left', -1)]:
                    q, c = camera(s, d, mode)
                    np.testing.assert_allclose(-q[:, 0, 3]/.4, direction*.23*np.arange(1, 5))
                    self.assertEqual(c, [27 if direction == 1 else 36]*4)

    def test_fixed_modalities(self):
        (d, a), (e, b) = PAIRS['I']
        self.assertEqual(a, b)
        self.assertTrue(d < a and e > b)
        (d, a), (e, b) = PAIRS['P']
        self.assertEqual(d, e)
        self.assertTrue(d < a and e > b)

    def test_geometry(self):
        videos, rows = panel(42600)
        self.assertEqual((len(videos), len(rows)), (7, 14))
        self.assertTrue(np.array_equal(videos[-44], videos[44][:, :, ::-1]))
        for r in rows:
            if r['a']:
                self.assertGreater(min(r['gaps'].values()), 0)
                self.assertGreater(r['pixels'][5], 0)
                self.assertFalse(any(r['pixels'][8:]))
                self.assertGreater(r['measured_m']*r['current_m'], 0)
                self.assertAlmostEqual(abs(r['current_m']), .12)
