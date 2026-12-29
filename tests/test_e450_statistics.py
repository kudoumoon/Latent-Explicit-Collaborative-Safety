"""Synthetic arrays only. No inference, rendering, or scientific outcome fitting."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from experiments.E4_30_decode.score import template
from experiments.E4_50_write_order.metrics import (centered, difference, matched, measure,
                                                    replay, symmetric, temporal)
from experiments.E4_50_write_order.protocol import ARMS, PILOT, SEEDS, keys
from experiments.E4_50_write_order.stats import CONDITIONS, RT, index_rows, summarize


def fixture():
    a = np.zeros((17, 2, 3, 3), np.uint8)
    b = a.copy()
    b[7:10, :, 0, :] = 255
    return (a, b), template([a, b])


def panel():
    refs, spec = fixture()
    originals = {}
    # Construct explicit pass and fail cases to test the exact gate directions.
    for arm, bit in product((*CONDITIONS, RT), (0, 1)):
        x = np.full(refs[0].shape, .2, np.float32)
        if arm in ("directed", RT):
            x[7:10, :, 0, :] = .9 if bit else .1
        elif arm == "separate":
            x[7:10, 0, 0] = .4
        else:
            x[7:10, 0, 0] = .3
        originals[arm, bit] = measure((41501, "L" if bit else "O", "left", 0, arm), x, refs, spec)
    results, noise = [], []
    for s, w, side, n in keys():
        bit = int(w == "B" or w == side[0].upper())
        for arm in (*CONDITIONS, RT):
            if arm == RT and n == 1:
                continue
            row = dict(originals[arm, bit], seed=s, world=w, side=side,
                       n=None if arm == RT else n)
            results.append(row)
            if arm != RT and not n:
                noise.append(dict(seed=s, world=w, side=side, arm=arm, rgb_mse=0.,
                                  future_rgb_mse=0., z_mse=0. if arm in ARMS else None))
    return results, noise


class Measures(unittest.TestCase):
    def test_replay_and_meaning_of_time(self):
        x = np.arange(17, dtype=np.float32).reshape(17, 1, 1, 1)
        y = replay(x)
        np.testing.assert_array_equal(x[1:], y[1:])
        self.assertEqual(y[0].item(), 16.)
        z = symmetric(x)
        np.testing.assert_array_equal(z[1:16], np.full_like(z[1:16], 8))
        np.testing.assert_array_equal(z[[0, 16]], x[[0, 16]])
        self.assertEqual(temporal(x, np.zeros_like(x, np.uint8)), (1., 1.))
        self.assertEqual(difference(x, y), 256/17)
        self.assertEqual(difference(x[1:], y[1:]), 0.)

    def test_midpoint_discriminates_constant_bias(self):
        refs, spec = fixture()
        row = measure((*PILOT, "joint"), np.zeros_like(refs[0], np.float32), refs, spec)
        for x in (0., .5, 1.):
            same = np.full(refs[0].shape, x, np.float32)
            records = [measure((41501, w, "left", 0, "joint"), same, refs, spec) for w in "OL"]
            self.assertEqual(matched(*records, "same")["r"], 0.)
            self.assertEqual(centered(same, refs[0], spec[0]), 0.)
        good = measure((41501, "L", "left", 0, "joint"), refs[1].astype(np.float32)/255,
                       refs, spec)
        self.assertEqual(matched(row, good, "same")["r"], 2.)
        with self.assertRaisesRegex(ValueError, "identity"):
            matched(row, dict(good, p=0.), "same")

    def test_conjunctive_investment_gates(self):
        rows, noise = panel()
        result, pairs, layouts = summarize(rows, noise)
        self.assertEqual((len(pairs), len(layouts)), (720, 96))
        self.assertTrue(result["retain_candidate"], result["gates"])
        self.assertEqual(len(result["comparisons"]["joint"]["local"]["leave_one_out"]), 12)
        self.assertEqual(result["versus_joint"]["directed"]["strict_repaired"], 48)
        check = deepcopy(rows)
        for r in check:
            if r["arm"] == "directed":
                r["temporal_mse"] += 1.
        fail = summarize(check, noise)[0]
        self.assertFalse(fail["gates"]["temporal_mse"])
        self.assertFalse(fail["retain_candidate"])
        with self.assertRaisesRegex(ValueError, "census"):
            index_rows(rows[:-1])
        with self.assertRaisesRegex(ValueError, "census"):
            summarize(rows, noise[1:])

    def test_absence_of_strict_repair_and_single_layout_support(self):
        rows, noise = panel()
        by_key = index_rows(rows)
        for s, w, side, n in keys():
            k = s, w, side, n
            if s == SEEDS[0]:
                continue
            by_key[(*k, "joint")].update(dict(by_key[(*k, "directed")], arm="joint"))
        result = summarize(rows, noise)[0]
        self.assertFalse(result["gates"]["loss_joint"])
        self.assertEqual(result["comparisons"]["joint"]["local"]["leave_one_out"]["41501"], 0.)
        for s, w, side, n in keys():
            k = s, w, side, n
            by_key[(*k, "joint")].update(dict(by_key[(*k, "directed")], arm="joint"))
        result = summarize(rows, noise)[0]
        self.assertFalse(result["gates"]["more_strict_repairs"])
        self.assertFalse(result["gates"]["r_joint"])
