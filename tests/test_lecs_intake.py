"""Boundary tests. The miniature arrays below are schema fixtures, not research evidence."""
from dataclasses import asdict, replace
from hashlib import sha256
from math import log
import unittest

import numpy as np

from scripts.study_data import coverage
from wms.smb import checked
from wms.study.intake import (gap_class, inspect_packet, original_packet, paired_planning, partition,
                              required_zero_event_trials)


def hexdigest(v):
    return sha256(v.encode()).hexdigest()


def packet(route="diverse"):
    t = 49
    bank = np.zeros((34, 3))
    bank[0, 2] = .6
    x = dict(rgb=np.zeros((t, 2, 3, 3), np.uint8), camera_cv=np.tile(np.eye(4), (t, 1, 1)),
             K_rgb=np.eye(3), t_s=np.arange(t)/24, actions_m=bank,
             depth_m=np.ones((t, 2, 3)), valid=np.ones((t, 2, 3), bool))
    stamps = [round(1e6*v/24)+50 for v in range(t)]
    meta = dict(split="train", family="F3" if route == "diverse" else "curved_arc",
                protocol=route, scene="a", mother="p", asset_family="drawer",
                trial="a0", source_sha256=hexdigest("input"), captured_us=stamps,
                available_us=[v+5 for v in stamps], query_us=stamps[-1]+5)
    original, pin = original_packet(checked(x, route, True))
    return original, dict(meta, expected_movement=pin)


def receipt():
    x, meta = packet()
    return inspect_packet(x, **meta)


class IntakeTests(unittest.TestCase):
    def test_alignment_with_native_interface(self):
        first = receipt()
        self.assertEqual(first.frames, 49)
        x, meta = packet("counterfactual")
        self.assertEqual(first.prefix_sha256, inspect_packet(x, **meta).prefix_sha256)
        self.assertNotEqual(first.movement_sha256, inspect_packet(x, **meta).movement_sha256)
        bad = dict(x)
        bad.pop("request_s")
        with self.assertRaises(ValueError):
            inspect_packet(bad, **meta)
        y, original = packet()
        rgb = y["rgb"].copy()
        rgb[0, 0, 1, 0] = 1
        changed = inspect_packet(dict(y, rgb=rgb), **original)
        self.assertNotEqual(first.prefix_sha256, changed.prefix_sha256)
        self.assertEqual(first.terminal_sha256, changed.terminal_sha256)
        self.assertNotIn("rgb", asdict(changed))

    def test_hidden_labels_and_invalid_frames(self):
        x, meta = packet()
        path = x["request_cv"].copy()
        path[0, 2, 0, 3] = .01
        for bad in (dict(x, arm=np.array(1)), dict(x, truth=np.array(0)),
                    dict(x, actions_m=np.zeros((34, 3))), dict(x, request_cv=path),
                    dict(x, request_s=np.arange(13)), dict(x, query_index=np.array(8)),
                    dict(x, valid=np.zeros_like(x["valid"])),
                    dict(x, command_m=np.array([0., 0., np.inf]))):
            with self.assertRaises(ValueError):
                inspect_packet(bad, **meta)
        for change in (dict(split="test"), dict(family="F4"), dict(source_sha256="."),
                       dict(available_us=[2_000_056]+meta["available_us"][1:]),
                       dict(captured_us=meta["captured_us"][:-1]),
                       dict(captured_us=[0]+meta["captured_us"][1:])):
            with self.assertRaises(ValueError):
                inspect_packet(x, **dict(meta, **change))

    def test_folds_preserve_registry_and_detect_links(self):
        a = receipt()
        b = replace(a, mother="q", scene="b", trial="b0", prefix_sha256=hexdigest("b"))
        c = replace(a, trial="c0", scene="c", mother="r",
                    split="dev", prefix_sha256=hexdigest("c"))
        d = replace(a, trial="d0", mother="q", scene="d", prefix_sha256=hexdigest("d"))
        for roster in ([a, a], [a, replace(c, scene=a.scene)], [a, replace(c, mother=a.mother)],
                       [a, replace(c, prefix_sha256=a.prefix_sha256)]):
            with self.assertRaises(ValueError):
                partition(roster)
        report = partition([a, b, c, d], folds=2)
        self.assertEqual(report, partition([d, c, a, b], folds=2))
        self.assertEqual(report["components"], dict(train=2, dev=1))
        self.assertEqual(report["shared_terminal_hashes"], 1)
        self.assertEqual(report["shared_asset_families"], 1)
        res = {item["trial"]: item["train_fold"] for item in report["allocation"]}
        self.assertIsNone(res["c0"])
        self.assertEqual(res["b0"], res["d0"])
        with self.assertRaises(ValueError):
            partition([a, b, c, d], by_asset=True)
        with self.assertRaises(ValueError):
            partition([a, b, c, d], folds=3)
        with self.assertRaises(ValueError):
            partition([a, b, replace(d, scene="a"), c], folds=2)

    def test_truth_intervals_are_separate_from_model_abstentions(self):
        self.assertEqual(gap_class(-1001, -1001), "PENETRATION")
        self.assertEqual(gap_class(-1000, 1000), "CONTACT")
        self.assertEqual(gap_class(1001, 5000), "FREE")
        for lo, hi in ((-1500, -1000), (-500, 1001), (-2000, 2000)):
            self.assertEqual(gap_class(lo, hi), "UNRESOLVED_TRUTH")
        with self.assertRaises(ValueError):
            gap_class(2, 1)

    def test_planning_units(self):
        for rate in (.05, .02, .01, .005):
            n = required_zero_event_trials(rate)
            self.assertTrue(n*log(1-rate) <= log(.05) < (n-1)*log(1-rate))
        self.assertEqual(required_zero_event_trials(.01), 299)
        self.assertEqual(paired_planning(sd=.1, margin=.03), 88)
        for value in (0, True, 1, float("nan")):
            with self.assertRaises(ValueError):
                required_zero_event_trials(value)

    def test_nested_development_assets(self):
        c = coverage()
        self.assertEqual(c["raw_protocol_totals"]["requests"], 2115)
        self.assertEqual(c["strict_diverse"]["train"]["actions"], 6630)
        self.assertEqual(c["cf_comparisons"]["dev"]["two_nonoriginal"]["groups"], 5)
        self.assertEqual(c["f3_train"]["dispatch"]["ORIGINAL_BLOCK"], 13)
        self.assertEqual([c["f3_train"][i] for i in ("active49", "active5", "active4")],
                         [79, 78, 77])

    def test_independent_roster_and_reference_only(self):
        from wms.study.intake import validate_roster
        a = receipt()
        row = {k: v for k, v in asdict(a).items() if k in
               ("split", "protocol", "family", "scene", "mother", "asset_family", "trial",
                "source_sha256", "input_sha256", "movement_sha256")}
        self.assertEqual(validate_roster([a], [row]), [a])
        x, meta = packet()
        new = inspect_packet(dict(x, K_rgb=np.diag([2., 2., 1.])), **meta)
        self.assertEqual(new.prefix_sha256, a.prefix_sha256)
        self.assertNotEqual(new.input_sha256, a.input_sha256)
        with self.assertRaises(ValueError):
            validate_roster([new], [row])
        for receipts, roster in (([], [row]), ([a], [row, row]), ([a], [dict(row, answer="yes")]),
                                 ([a, a], [row]), ([a], [dict(row, mother="changed")])):
            with self.assertRaises(ValueError):
                validate_roster(receipts, roster)
        for protocol in ("main", "f1_control", "diverse", "counterfactual"):
            with self.assertRaises(ValueError):
                replace(a, protocol=protocol, family="F4")

    def test_original_movement_and_side_channels(self):
        x, meta = packet()
        stop = dict(x, command_m=np.zeros(3), request_cv=np.tile(np.eye(4), (1, 13, 1, 1)))
        with self.assertRaisesRegex(ValueError, "wrong original"):
            inspect_packet(stop, **meta)
        history = dict(meta, protocol="f1_control", family="F1")
        self.assertEqual(inspect_packet(x, **history).frames, 49)
        for key in ("path_m", "fractions", "yaw_deg"):
            with self.assertRaises(ValueError):
                inspect_packet(dict(x, **{key: np.array([0., 1.])}), **history)
        with self.assertRaises(ValueError):
            inspect_packet(x, **dict(history, family="F3"))
        with self.assertRaises(ValueError):
            replace(receipt(), protocol="f1_control", family="F1", frames=1)

    def test_reference_disagreement_stays_in_ledger(self):
        from wms.study.intake import truth_ledger
        keys = ["s", "t"]
        a = truth_ledger(keys, [("s", -1010, -990), ("t", 1000, 1000)])
        self.assertEqual(a["total"], 2)
        self.assertEqual(a["counts"], {"UNRESOLVED_TRUTH": 1, "CONTACT": 1})
        self.assertFalse(a["complete_three_class"])
        with self.assertRaises(ValueError):
            truth_ledger(keys, [("t", 1000, 1000)])

    def test_paired_micro_planning_uses_mother_exposure(self):
        from wms.study.intake import ratio_planning
        pairs = [(-1, 2), (0, 8), (0, 0)]
        a = ratio_planning(pairs, margin=.03)
        b = ratio_planning([(2*x, 2*n) for x, n in pairs], margin=.03)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["pilot_rate_difference"], -.1)
        self.assertEqual(a["exposed_clusters"], 2)
        self.assertEqual(a["pilot_clusters"], 3)
        for bad in [[(1, 0), (0, 1)], [(1, 1), (2, 2)], [(0, 1), (0, 0)]]:
            with self.assertRaises(ValueError):
                ratio_planning(bad, margin=.03)
