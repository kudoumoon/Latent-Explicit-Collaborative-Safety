"""Algebra and wiring tests only. Test-only arrays never become experiment evidence."""
from itertools import product
import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_29_increment.run import SEEDS
from experiments.E4_38_reread.routes import ARMS, cases
from experiments.E4_38_reread.score import evaluate, support
from experiments.E4_47_switch_bound import run
from experiments.E4_47_switch_bound.bounds import (GROUPS, address, layout, projection,
                                                     summarize, switches)


def records(loss, protected=None, signed=None, enabled=(True, True)):
    base = np.full((2, 2, 8), -.1)
    return layout(loss, loss if protected is None else protected, base if signed is None else signed,
                  enabled, enabled)


class SwitchTests(unittest.TestCase):
    def test_bruteforce_optima_and_tight_interaction(self):
        for mask in ([False, False], [False, True], [True, False], [True, True]):
            for values in product((-1., 0., 1.), repeat=4):
                x = np.array(values).reshape(2, 2) * np.array(mask)[:, None]
                doors = switches(x, mask, mask)
                exhaustive = {name: [] for name in GROUPS}
                interactions = []
                for bits in product((0, 1), repeat=4):
                    raw = np.array(bits).reshape(2, 2)
                    allowed = raw * np.array(mask)[:, None]
                    score = (x * allowed).mean()
                    exhaustive["Q"].append(score)
                    if (raw == raw[:1]).all():
                        exhaustive["N"].append(score)
                    if (raw == raw[:, :1]).all():
                        exhaustive["H"].append(score)
                    if raw.max() == raw.min():
                        exhaustive["C"].append(score)
                    interactions.append(abs(projection(x, allowed, mask)["interaction"]))
                for name, candidates in exhaustive.items():
                    p = projection(x, doors[name], mask)
                    self.assertAlmostEqual(p["mean_gain"], max(candidates))
                    self.assertAlmostEqual(p["interaction_bound"], max(interactions))

    def test_support_confound_and_single_history(self):
        gain = np.array([[0., 0.], [-.2, .2]])
        mask = [False, True]
        gates = switches(gain, mask, [False, False])
        np.testing.assert_array_equal(gates["Q"], gates["N"])
        self.assertFalse(gates["H"].any())
        self.assertAlmostEqual(projection(gain, gates["N"], mask)["interaction"], .025)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            projection(gain, np.ones_like(gain), mask)
        with self.assertRaisesRegex(ValueError, "zero-support"):
            switches(gain, mask, [True, True])

    def test_strict_repair_and_tie(self):
        loss = np.full((2, 2, 8), .25)
        loss[..., 1] = .05
        signed = np.full_like(loss, -.35)
        signed[1, :, 1] = [0., .2]
        row = records(loss, signed=signed)
        self.assertEqual(row["maximum_strict_repairs"], 1)
        self.assertEqual(row["fixed"]["indexed"]["net_credit"], 1.5)
        signed[1, :, 1] = 0.
        row = records(loss, signed=signed)
        self.assertEqual(row["maximum_strict_repairs"], 0)
        self.assertEqual(row["fixed"]["indexed"]["net_credit"], 1.)
        self.assertTrue(all(map(all, row["selectors"]["address"]["read"])))

    def test_unconstrained_competitor_and_refit(self):
        losses = np.full((2, 2, 8), .2)
        losses[..., 1] = .15
        losses[..., 2] = .01
        protect = np.full_like(losses, .1)
        protect[..., 2] = .11
        row = records(losses, protect)
        losses[..., 2] = .2
        other = records(losses, protect)
        result = summarize([row, other], [11, 12], 100)
        self.assertEqual(result["fixed_selection"]["F"]["arm"], "uniform")
        self.assertEqual(result["fixed_selection"]["admissible"]["arm"], "indexed")
        self.assertEqual(result["fixed_selection"]["F"]["delete_one"], ["indexed", "uniform"])
        self.assertLess(result["stats"]["F_minus_Q"]["mean"], 0.)
        self.assertEqual(result["stats"]["H_minus_Q"]["mean"], 0.)

    def test_zero_cost_and_no_silent_removal(self):
        row = records(np.zeros((2, 2, 8)))
        positive = records(np.ones((2, 2, 8)))
        self.assertFalse(any(map(any, row["selectors"]["Q"]["read"])))
        all_zero = summarize([row, row], [11, 12], 100)
        stats = all_zero["stats"]["F_minus_Q_over_F"]
        self.assertIsNone(stats["mean"])
        self.assertEqual(stats["undefined_draws"], 100)
        mixed = summarize([row, positive], [11, 12], 100)
        ratio = mixed["stats"]["H_minus_Q_over_F"]
        self.assertIn(None, ratio["delete_one"])
        self.assertIsNone(ratio["ci"])
        self.assertGreater(ratio["undefined_draws"], 0)
        json.dumps(mixed, allow_nan=False)

    def test_addresses_precede_labels(self):
        self.assertFalse(address([]))
        self.assertTrue(address([[1, [3120, 4679]]]))
        self.assertFalse(address([[1, [3119, 4680]]]))
        ops, gates, _, _ = run.manifest()
        self.assertEqual(len(ops), 192)
        self.assertEqual(sum(gates.values()), 13)
        self.assertEqual([k for k, v in gates.items() if k[1] == "O" and v],
                         [(41509, "O", "left")])

    def test_no_change_fixture_and_audit_rejections(self):
        # Test schema compatibility with E4.38. No score export or model call.
        ops, time_two, native, _ = run.manifest()
        rows = []
        calibration = []
        for key in cases():
            for n, arm in product((0, 1), ARMS):
                base = native[(*key, n)]
                op = ops[(*key, arm)]
                local = base["mse_on" if base["bit"] else "mse_off"]
                area = base["pixels"] * 3
                left = run.CHANNELS - area
                other = (base["future_mse"] * run.CHANNELS - local * area) / left
                record = {k: v for k, v in base.items() if k != "stage"}
                row = dict(**record, arm=arm, native_accuracy=base["accuracy"],
                           native_direction="off", direction="off", operator=op["operator"],
                           support=support(op["pairs"]), alias=op["alias"], rgb="test",
                           protected_mse=other, local_mse=local, local_channels=area,
                           protected_channels=left, error=1-base["accuracy"], credit_gain=0.,
                           unchanged_p=True, unchanged_rgb=True, arm_minus_indexed=0.,
                           native_minus_arm=0.)
                rows.append(row)
                if n == 0 and arm == "native":
                    calibration.append(dict(row, arm="roundtrip", n=None))
        audited = run.audit_rows(rows, ops, native)
        measured, _ = evaluate(rows, calibration)
        with patch.object(run, "source", return_value=(audited, time_two, measured)):
            groups, report = run.analyze("fixture")
        self.assertEqual(len(groups), len(SEEDS))
        self.assertEqual(report["full"]["strict_repair_ceiling"], 0)
        self.assertEqual(report["full"]["stats"]["F_minus_Q"]["mean"], 0)
        self.assertNotIn("necessary_gates", report["double_support"])
        json.dumps(report, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "scoring census"):
            run.audit_rows(rows[:-1], ops, native)
        with self.assertRaisesRegex(ValueError, "operator"):
            run.audit_rows([dict(rows[0], alias="other")] + rows[1:], ops, native)
        with self.assertRaisesRegex(ValueError, "invalid fraction"):
            run.audit_rows([dict(rows[0], protected_mse=np.nan)] + rows[1:], ops, native)
        with self.assertRaisesRegex(ValueError, "signed contrast"):
            run.audit_rows([dict(rows[0], p=0.)] + rows[1:], ops, native)
