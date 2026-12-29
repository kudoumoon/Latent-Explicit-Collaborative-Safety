"""Synthetic unit tests for pair alignment, aliases and coverage. No paper data."""
from copy import deepcopy
import unittest

import numpy as np

from experiments.E4_29_increment.run import KEYS, bits
from experiments.E4_30_decode.score import SHAPE
from experiments.E4_49_sensor_challenge.measure import altered, overlay, spatial
from experiments.E4_49_sensor_challenge.sensor import ARMS
from experiments.E4_49_sensor_challenge.stats import analyze, check_row, matched


def example(key):
    bit = bits(key[1], key[2])
    rows = {}
    for arm in ARMS:
        hit = bool(bit and arm == "project")
        a, b = (.2, .01) if hit else (.02, .2)
        damage = dict(pixels=0, sse_change=0., worse=0, better=0, same=0)
        change = dict(changed=int(hit), alias=not hit, rms=.2 if hit else 0.,
                      spill=damage, uncertain=damage, unmodified=damage)
        local = b if bit else a
        total = 16*480*832*3
        accuracy = float(bit == hit)
        rows[arm] = dict(p=a-b, mse_on=b, mse_off=a, local_mse=local, bit=bit, mse=.1,
                         first=.01, last=.1, pixels=2, accuracy=accuracy, error=1.-accuracy,
                         local_channels=6, protected_channels=total-6, protected_mse=.01,
                         future_mse=(6*local+(total-6)*.01)/total, alteration=change,
                         rgb=str(hit), seams=1, seam_mse=.1, temporal_mse=.2)
    mask = dict(total=2, proposal=2, intersection=2, target=2, missed=0, spill=0, band=0,
                band_proposed=0, band_truth=0)
    return dict(key=key, mask=mask, outer=bool(bit), opposite=False, arms=rows)


class MetricsTests(unittest.TestCase):
    def test_frozen_pairing_and_gate(self):
        data = [example(k) for k in KEYS]
        stats, pairs = analyze(data)
        self.assertEqual(len(pairs), 96*5)
        self.assertEqual([stats[name]["paired"] for name in
                          ("full", "preregistered", "remainder")], [96, 24, 72])
        self.assertIsNone(stats["preregistered"]["decisions"])
        self.assertTrue(stats["full"]["decisions"]["saturation"]["project"])
        self.assertTrue(stats["full"]["decisions"]["texture"])
        for i in data:
            i["arms"]["project"]["protected_mse"] = .011
            i["arms"]["project"]["future_mse"] += .001*(16*480*832*3-6)/(16*480*832*3)
        self.assertFalse(analyze(data)[0]["full"]["decisions"]["saturation"]["project"])

    def test_duplicate_pair_bad_score(self):
        row = example(KEYS[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            matched([row, deepcopy(row)], "mean")
        row["arms"]["flip"]["p"] *= -1.
        with self.assertRaisesRegex(ValueError, "score"):
            check_row(row)

    def test_sparse_change_and_spill(self):
        stripes = [[0, 0, 0] for _ in range(17)]
        stripes[8] = [2, 1, 3]
        surface = dict(sign=1, stripes=stripes)
        mask = np.zeros((3, *SHAPE[1:3]), bool)
        mask[1, :, -1] = True
        inside, band, stats = spatial(surface, mask)
        self.assertEqual(stats["spill"], 480)
        self.assertEqual(stats["missed"], 0)
        self.assertEqual(stats["band"], 960)
        frame = np.zeros(SHAPE, np.float32)
        target = np.zeros(SHAPE, np.uint8)
        proposal = np.ones((480, 2, 3), np.float32)
        result = overlay(frame, surface, proposal, "project", inside)
        self.assertTrue(np.array_equal(frame[~inside], result[~inside]))
        audit = altered(result, frame, target, inside, band, mask)
        self.assertEqual(audit["changed"], 960)
        self.assertEqual(audit["spill"]["worse"], 480)
        self.assertEqual(audit["spill"]["sse_change"], 1440.)
        self.assertEqual(audit["uncertain"]["same"], 480)
