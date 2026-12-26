import unittest

import numpy as np
import torch

from experiments.E4_67C9_motion.content import describe, describe_all, describe_sides, site_info


class TestContent(unittest.TestCase):
    def setUp(self):
        self.w = np.zeros((13, 30, 52), dtype=np.int32)
        self.t = torch.zeros((13, 30, 52, 2), dtype=torch.bfloat16)

    def test_time_and_missing(self):
        self.t[:, :, :, 0] = torch.arange(13).reshape(-1, 1, 1)
        self.t[0, 0, 0, 1] = 8
        self.t[2, 0, 0, 1] = 16
        self.t[8, 0, 0, 1] = 12
        self.t[10, 0, 0, 1] = 64
        self.w[[0, 2, 8], 0, 0] = [144, 1, 5]
        copy = self.t.clone()
        v = describe(self.t, self.w)
        self.assertEqual(set(v), {'global', 'local', 'shift'})
        self.assertTrue(torch.equal(self.t, copy))
        np.testing.assert_allclose(v['global'][::2], [2, 6.5, 10.5])
        np.testing.assert_allclose(v['global'][1::2], np.array([24/5, 12/4, 64/4])/1560)
        np.testing.assert_allclose(v['local'][::2], 0)
        np.testing.assert_allclose(v['local'][1::2], np.array([12, 12, 0])*(1-1/1560))
        np.testing.assert_allclose(v['shift'][1::2], np.array([-12, -12, 0])/1560)
        info = site_info(self.w)
        np.testing.assert_array_equal(np.flatnonzero(info['missing'] == 0), [0, 2, 8])
        self.assertEqual(info['count'].sum(), 150)
        self.assertEqual(info['overlap'].sum(), 0)
        self.assertTrue(all(x.dtype == np.float64 and x.shape == (13,) for x in info.values()))

    def test_equal_mass_shift_carries_original_sign(self):
        self.w[:, 12, 4] = 3
        self.w[:, 12, 30] = 1
        self.t[:, 12, 4, 0] = 8
        self.t[:, 12, 30, 0] = -8
        v = describe_all(self.t, self.w)
        a, b = -43/52, 9/52
        np.testing.assert_allclose(v['local'][::2], 4)
        np.testing.assert_allclose(v['shift'][::2], -4)
        np.testing.assert_allclose(v['side'][::2], 6*a-2*b)
        np.testing.assert_allclose(v['side_shift'][::2], -6*a+2*b)
        np.testing.assert_allclose(v['side_global'][::2], 8*(a-b)/1560)
        info = site_info(self.w)
        np.testing.assert_allclose(info['center'], (3*a+b)/4)
        np.testing.assert_allclose(info['second'], (3*a*a+b*b)/4)
        np.testing.assert_allclose(info['overlap'], .5)
        np.testing.assert_allclose(info['tiles'], 2)
        for key, x in describe_sides(self.t, self.w).items():
            np.testing.assert_array_equal(v[key], x)

    def test_mirror_and_per_frame_offsets(self):
        rng = np.random.default_rng(8126)
        self.w[:, 12, [20, 47]] = [5, 4]
        self.t = torch.from_numpy(rng.integers(-10, 10, self.t.shape)).bfloat16()
        values = describe_all(self.t, self.w)
        mirrored = describe_all(self.t.flip(2), self.w[:, :, ::-1])
        offsets = torch.arange(13, dtype=torch.bfloat16).reshape(-1, 1, 1, 1)
        changed = describe_all(self.t+offsets, self.w*2)
        for k, x in values.items():
            self.assertEqual(x.shape, (6,))
            self.assertEqual(x.dtype, np.float64)
            sign = -1 if k.startswith('side') else 1
            np.testing.assert_allclose(mirrored[k], sign*x, atol=1e-12)
            if k != 'global':
                np.testing.assert_allclose(changed[k], x, atol=1e-12)

    def test_no_sites_and_rejection(self):
        self.t.fill_(3.)
        empty = describe_all(self.t, self.w)
        for k, x in empty.items():
            np.testing.assert_array_equal(x, 3. if k == 'global' else 0.)
        np.testing.assert_array_equal(site_info(self.w)['missing'], 1.)
        for w in (self.w[:-1], self.w.astype(float), self.w-1, self.w+145):
            with self.assertRaises(ValueError):
                describe_all(self.t, w)
        for t in (self.t.float(), self.t[:12], self.t[:, :, :-1], self.t[..., :0]):
            with self.assertRaises(ValueError):
                describe_all(t, self.w)
        self.t[1, 3, 5, 0] = torch.nan
        with self.assertRaises(ValueError):
            describe_all(self.t, self.w)
