import unittest

import numpy as np

from experiments.E4_29_increment.run import KEYS, bits
from experiments.E4_45_revisit_bound.bounds import ARMS, CAPACITY, EPS, fit_pair, template_interval
from experiments.E4_45_revisit_bound.stats import analyze, transitions
from experiments.E4_45_revisit_bound.run import reference_check


class ReachableTests(unittest.TestCase):
    def setUp(self):
        self.x = np.ones((16, 32, 3), dtype=float)
        self.y = np.zeros_like(self.x)

    def test_opposing_unbiased_views(self):
        r = fit_pair(self.x, self.y, self.x*.5)
        self.assertEqual(r["sse"]["native"]/r["n"], .25)
        self.assertEqual(r["improvement"]/r["n"], .25)
        self.assertEqual(r["sse"]["mean"], 0)
        self.assertTrue(all(r["sse"][i] == 0 for i in CAPACITY))

    def test_agree_and_wrong(self):
        r = fit_pair(self.x, self.x, self.y)
        self.assertEqual(set(r["sse"].values()), {r["n"]})
        self.assertEqual(r["zeros"], r["active"])
        t = template_interval(self.x, self.x, self.x, self.x.size*3, -.1, 1, 0.)
        self.assertEqual(set(t["radius"].values()), {0.})
        self.assertEqual(t["policy_p"]["pixel"], -.1)

    def test_spatial_subsets_and_extrema(self):
        uv = self.x.copy()
        uv[:, 16:] = -1.
        r = template_interval(self.x, self.y, uv, self.x.size*3, -.2, 1, 0.)
        self.assertEqual(r["radius"]["frame"], 0.)
        for level in ("pixel", "block"):
            self.assertAlmostEqual(r["radius"][level], 2./3)
            self.assertAlmostEqual(r["policy_p"][level], 2./3-.2)
        # Shared RGB coefficient, so opposing color channels cancel.
        uv[..., 1] = -uv[..., 0]
        uv[..., 2] = 0.
        r = template_interval(self.x, self.y, uv, self.x.size*3, .01, 0, 0.)
        self.assertEqual(r["radius"]["pixel"], 0.)

    def test_block_mask_and_zero_blocks(self):
        target = self.x.copy()
        target[:, 16:] = 0.
        r = fit_pair(self.x, self.y, target)
        self.assertEqual(r["sse"]["block"], 0.)
        self.assertGreater(r["sse"]["frame"], 0.)
        mask = np.zeros(target.shape[:2], bool)
        mask[0, 0] = mask[-1, -1] = True
        target[1, 2] = -1000.
        r = fit_pair(self.x, self.y, target, mask)
        self.assertEqual(r["n"], 12)
        self.assertEqual(r["sse"]["block"], 0.)
        self.assertEqual(r["active"]["pixel"], 2)

    def test_clip_to_endpoint(self):
        r = fit_pair(self.x, self.y, self.x*2)
        self.assertEqual(r["sse"]["block"], r["n"])
        self.assertEqual(r["clipped"]["pixel"], 512)

    def test_asymmetric_truth_rejected(self):
        r = np.zeros((17, 16, 32, 3), dtype=np.uint8)
        r[1] = 1
        with self.assertRaises(ValueError):
            reference_check([r, r])

    def test_boundary_is_not_repair(self):
        r = dict(bit=1, p=-.2, policy_p={"frame": EPS}, adverse_p={"frame": -.4})
        z = transitions(r, "frame")
        self.assertEqual((z["repaired"], z["boundary"], z["positive"]), (0, 1, 1))

    def test_no_and_all_repairs_and_census(self):
        data = []
        for seed, world, side, n in KEYS:
            bit = bits(world, side)
            losses = {arm: .2 if arm in CAPACITY else .3 for arm in ARMS}
            data.append(dict(seed=seed, world=world, side=side, n=n, p=-.1, bit=bit, current=.4,
                             full=losses, local=losses, policy_p=dict.fromkeys(ARMS, -.1),
                             adverse_p=dict.fromkeys(CAPACITY, -.1)))
        self.assertFalse(analyze(data)["invest"])
        for r in data:
            if r["bit"]:
                r["policy_p"].update(dict.fromkeys(CAPACITY, .1))
        self.assertTrue(analyze(data)["invest"])
        with self.assertRaises(ValueError):
            analyze(data[1:])
