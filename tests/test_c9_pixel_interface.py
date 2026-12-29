import unittest

import numpy as np

from experiments.E4_67C9_motion.pixel_fit import train
from experiments.E4_67C9_motion.pixel_read import VARIANTS, READS, extract


class ControlTests(unittest.TestCase):
    def test_complete_shapes(self):
        rgb = np.zeros((49, 360, 624, 3), dtype=np.uint8)
        rgb[-1, :12, :12] = 255
        sites = np.zeros((13, 30, 52), dtype=np.int32)
        sites[:, 0, 0] = 1
        r = extract(rgb, sites, sites[None])
        self.assertEqual(len(r), 19)
        for field in VARIANTS:
            for read in READS:
                k = field+'_'+read
                self.assertTrue(np.array_equal(r['B_'+k], r['C_'+k][0]))
        self.assertFalse(np.array_equal(r['B_raw_local'], r['B_last_local']))
        self.assertTrue(np.all(r['B_last_local'] > .9))

    def test_no_shift_makes_identical_interventions(self):
        rng = np.random.default_rng(576)
        n, m = 12, 3
        counts = [1, 2, 1, 0]*3
        d = [rng.normal(size=(k, m)) for k in counts]
        x = {}
        for field in VARIANTS:
            shared = rng.normal(size=(n, 4))
            single = [rng.normal(size=(k, 4)) for k in counts]
            for key in READS:
                x['B_'+field+'_'+key] = shared
                x['C_'+field+'_'+key] = single
        offset = rng.normal(size=(n, m))
        data = dict(actions=rng.normal(size=(n, m, 3)), local=rng.normal(size=(n, m, 5)))
        z, weights, _ = train(data, rng.integers(2, size=(8, m)), offset, d,
                              rng.normal(size=(n, 5)), x)
        self.assertEqual(len(z), 24)
        self.assertEqual(len(weights), 18)
        for field in VARIANTS:
            for prefix in ('B_', 'C_'):
                k = prefix+field+'_local'
                np.testing.assert_allclose(z[k], z[k+'_replace'], atol=1e-12)
            np.testing.assert_array_equal(z['C_'+field+'_local'][-1], offset[-1])
