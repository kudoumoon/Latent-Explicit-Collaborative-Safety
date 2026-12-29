"""Synthetic CPU checks for the C11-B2 address diagnostic."""
import json
import unittest

import numpy as np

from experiments.E4_67C11_value.address_control import _design, fit_address
from experiments.E4_67C11_value.physical_value import current, estimate, fixed


class AddressControl(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.plan = np.tile(fixed(), (321, 1, 1))
        self.actions = rng.normal(size=(321, 34, 3))
        self.actions[:, :, 1] = 0.
        self.actions[:, 0] = 0.
        self.actions[:, 1] = [3., 0., -4.]
        self.now = current(dict(actions=self.actions, last=rng.normal(size=(321, 34, 25))))
        self.y = rng.integers(0, 2, size=(231, 34), dtype=np.int8)
        self.y[:, 0] = -1

    def test_fixed_is_current_only(self):
        x = _design(self.plan, self.now, self.actions)
        self.assertEqual(x.shape, (321, 34, 128))
        np.testing.assert_array_equal(x[..., :32], self.now)
        np.testing.assert_array_equal(x[..., 32:], 0.)
        base, _ = estimate(self.now[:231], self.y)
        logits, audit = fit_address(self.plan, self.now, self.actions, self.y)
        np.testing.assert_allclose(logits, base.logit(self.now), atol=1e-10, rtol=0)
        np.testing.assert_array_equal(audit['beta'][32:], 0.)
        self.assertEqual(audit['penalty'], .01)
        self.assertEqual(audit['n'], 231*33)

    def test_slot_coordinates_direction_and_stop(self):
        self.plan[17, 8, -1] = 8*1560 + 2*52 + 51
        x = _design(self.plan, self.now, self.actions)
        extra = x[..., 32:].reshape(321, 34, 12, 2, 4)
        row, col = divmod(int(fixed()[8, -1]) - 8*1560, 52)
        d = np.array([(2-row)/29, (51-col)/51])
        np.testing.assert_allclose(extra[17, 1, 8], np.outer(d, [1., .6, -.8, 5.]))
        np.testing.assert_array_equal(extra[17, 0, 8], np.outer(d, [1., 0., 0., 0.]))
        extra[17, :, 8] = 0.
        np.testing.assert_array_equal(extra, 0.)

    def test_replay_and_training_boundary(self):
        self.plan[::2, 0, -1] = 0
        self.plan[1::2, 0, -1] = 1559
        # A direction-dependent effect that reverses with the address.
        self.y[:, 1:] = (self.actions[:231, 1:, 0] > 0) ^ (self.plan[:231, 0, -1:] == 0)
        scores, audit = fit_address(self.plan, self.now, self.actions, self.y)
        restored = json.loads(json.dumps(audit, allow_nan=False))
        x = _design(self.plan, self.now, self.actions)
        np.testing.assert_allclose(x @ restored['beta'] + restored['intercept'], scores)
        self.assertGreater(np.max(np.abs(restored['beta'][32:])), 0.)
        self.assertIn('not cross-fitted', audit['diagnostic'])

        # Change an excluded candidate and just one development history.
        self.now[0, 0, 7:] += 100.
        self.plan[231, 0, -1] = 0
        other, replay = fit_address(self.plan, self.now, self.actions, self.y)
        self.assertEqual(replay, audit)
        np.testing.assert_array_equal(other[1:231], scores[1:231])
        np.testing.assert_array_equal(other[232:], scores[232:])
        self.assertGreater(np.max(np.abs(scores[231]-other[231])), 0.)

    def test_illegal_layout_or_labels_stop(self):
        for slot, index, value in [(0, 0, 0), (1, -1, 1559), (2, -1, fixed()[2, 1])]:
            plan = self.plan.copy()
            plan[-1, slot, index] = value
            with self.assertRaises(ValueError):
                fit_address(plan, self.now, self.actions, self.y)
        for bad in [self.y[:230], np.tile(self.y[0], (321, 1)), self.y+1,
                    np.full_like(self.y, -1), np.minimum(self.y, 0)]:
            with self.assertRaises(ValueError):
                fit_address(self.plan, self.now, self.actions, bad)
        self.y[0, 0] = 0
        with self.assertRaises(ValueError):
            fit_address(self.plan, self.now, self.actions, self.y)

    def test_candidate_order_and_misalignment(self):
        self.plan[:, 0, -1] = 0
        x = _design(self.plan, self.now, self.actions)
        reversed_actions = self.actions[:, ::-1]
        flipped = _design(self.plan, self.now[:, ::-1], reversed_actions)
        np.testing.assert_array_equal(flipped, x[:, ::-1])
        with self.assertRaises(ValueError):
            _design(self.plan, self.now, reversed_actions)
        self.now[-1, 0, -1] = np.nan
        with self.assertRaises(ValueError):
            fit_address(self.plan, self.now, self.actions, self.y)
