"""Synthetic B0 reversals, same-address intersection and lossless serialization."""
import unittest

import numpy as np
from experiments.E4_67C11_value.motion_votes import STATIC, DEEPER, SUPPORT
from experiments.E4_67C11_value.vote_audit import outcomes, supported, types
from experiments.E4_67C11_value.vote_export import encode, decode


class VoteTests(unittest.TestCase):
    def test_c9_interaction_sign_and_count(self):
        y = np.zeros((26, 3, 34), dtype=int)
        y[:, 0, 2] = 1
        y[-1, 2, 3] = 2  # 25 times 16 stable controls, then 8+7.
        for bit, right in [(1, 415), (0, 0)]:
            x = (y == bit).astype(int)
            x[..., 1] = 0
            s = outcomes(x, y, np.ones_like(y, bool), np.arange(26))
            self.assertEqual(s['interaction'], dict(n=415, right=right, wrong=415-right, tied=0))
            self.assertEqual(s['by_history']['n'], 52)
            self.assertEqual(s['groups']['BLOCK']['scene_counts'][0], [1, bit, bit])

    def test_round_trip(self):
        a = np.zeros((34, 3))
        a[[0, 8, 33], 2] = .8
        x = np.zeros((2, 9, 3))
        x[..., 2] = .5
        m = dict(valid=np.array([True, False]), x0=x, measured=x,
                 state=np.full((2, 9), SUPPORT))
        code = encode(a, m)
        r = decode(code, [1, 0])
        np.testing.assert_array_equal(np.flatnonzero(r['hit'][:, 1, STATIC]), [0, 8, 33])
        self.assertFalse(r['hit'][:, 0].any())
        np.testing.assert_array_equal(r['hit'], r['supported'])
        self.assertFalse(types(code, slice(None))['changed_match'].any())

    def test_motion_and_disappearance_must_share_an_address(self):
        same = np.zeros((34, 3, 9), bool)
        same[21, :2, 1] = True
        state = np.zeros((3, 9), int)
        state[1:, STATIC] = DEEPER
        c = np.packbits(same, axis=0)
        out = types(dict(hit=c, supported=c, state=state), slice(None))
        np.testing.assert_array_equal(out['changed_match'][21], [False, True, False])
        self.assertEqual(supported(out['matched'][21], out['changed_match'][21]),
                         dict(n=3, only_block=1, only_free=0, neither=1, both=1))
