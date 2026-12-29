"""Exercise the complete *synthetic* scoring loop and the second-segment seam."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_50_write_order import score
from experiments.E4_50_write_order.protocol import ARMS, keys
from experiments.E4_50_write_order.stats import CONDITIONS, RT, summarize


class Scoring(unittest.TestCase):
    def setUp(self):
        ref = np.zeros((17, 2, 3, 3), np.uint8)
        other = ref.copy()
        other[7:10, :, 0, :] = 255
        self.refs = [ref, other]
        self.videos, self.prior = {}, {}
        for k in keys():
            x = ref.astype(np.float32)
            x[:, :, 1] = (k[3]+1)/4
            post = np.full_like(x, .1)
            post[0] = x[-1]
            self.prior[k] = x
            for arm in ARMS:
                self.videos[(*k, arm)] = None, post
            ctrl = (*k[:3], None)
            self.prior[ctrl] = ref.astype(np.float32)
            self.videos[(*ctrl, RT)] = None, ref.astype(np.float32)

    def run_scoring(self):
        with patch.dict(score.os.environ, PANEL="/synthetic"), \
                patch.object(score, "ledgers", return_value=([],)), \
                patch.object(score, "references", return_value=self.refs), \
                patch.object(score, "load_video", side_effect=lambda _, row: row), \
                patch.object(score, "endpoint_record", return_value=(None, None)), \
                patch.object(score, "exact_endpoint", return_value=np.zeros((1,), np.float32)), \
                patch("builtins.print"):
            return score.collect({}, self.videos, None, self.prior)

    def test_full_denominators(self):
        scores, effects = self.run_scoring()
        self.assertEqual((len(scores), len(effects)), (720, 336))
        result, _, _ = summarize(scores, effects)
        self.assertFalse(result["retain_candidate"])
        self.assertEqual({r["arm"] for r in effects}, set(CONDITIONS))
        self.assertEqual(result["calibration_pairs"], 24)
        for r in effects:
            self.assertGreater(r["rgb_mse"], 0)
            if r["arm"] in ARMS:
                self.assertEqual(r["z_mse"], 0)
                self.assertEqual(r["future_rgb_mse"], 0)
            else:
                self.assertIsNone(r["z_mse"])

    def test_corrupt_seam_stops(self):
        self.videos[(*keys()[0], "directed")][1][0] = 1.
        with self.assertRaisesRegex(ValueError, "second excursion seam"):
            self.run_scoring()

    def test_asymmetric_reference_stops(self):
        self.refs[0][1, 0] = 255
        with self.assertRaisesRegex(ValueError, "asymmetric reference"):
            self.run_scoring()
