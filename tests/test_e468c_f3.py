"""Synthetic checks only. The training handoff is not needed by this test suite."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from experiments.E4_68C_future import f3


class F3Tests(unittest.TestCase):
    def test_numeric_boundary(self):
        pkg = Mock()
        pkg.read.return_value = dict(camera_cv=[], t_s=[], query_index=48, K_rgb=[], labels=[])
        with self.assertRaisesRegex(ValueError, "calibration fields"):
            f3.bank(pkg, "observations/history", list(range(13)))
        with self.assertRaisesRegex(ValueError, "route"):
            f3.bank(pkg, "scoring/history", list(range(13)))
        pkg.array.assert_not_called()

    def test_permuted_dispatch_and_wrong_trial(self):
        base = dict(version="F3-joint-1.0", protocol="diverse", family="F3", split="train", parent_key="p",
                    group_key="g", cluster_key="c", history_key="h", request_key="r", branch_key="b",
                    decision_key="d", trial_key="t")
        history = dict(base, query_frame=48)
        perm = list(reversed(range(34)))
        route = dict(base, order_dispatch_to_native=perm)
        rows = [dict(candidate_key=f"k{i}", dispatch_idx=i, bank_row=i, native_idx=perm[i],
                     role=["ORIGINAL", "STOP"][i] if i < 2 else "ALT") for i in reversed(range(34))]
        request = dict(route, duration_s=1, node_times_s=np.arange(13) / 12, candidates=rows)
        keys, order = f3.candidates(history, request, route)
        self.assertEqual((keys[0], order[0]), ("k0", 33))
        with self.assertRaisesRegex(ValueError, "trial_key"):
            f3.candidates(history, request, dict(route, trial_key="other"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            f3.candidates(history, dict(request, candidates=rows + rows[:1]), route)

    def test_contact_and_review(self):
        for bounds, expected in [([-.001, .001], "CONTACT"), ([-.002, 0], "REVIEW"),
                                 ([-.002, -.0011], "BLOCK"), ([.0011, .1], "FREE")]:
            self.assertEqual(f3.status(bounds), expected)
        self.assertEqual(f3.joint([1., 2.], [.75, None]), [.75, 2.])
        with self.assertRaises(ValueError):
            f3.status([np.nan, .2])

    def test_length_extension_vs_motion(self):
        vectors = np.array([[.4, 0.], [.8, 0.], [0., 0.]])
        points = np.array([[.75, 0, 1], [.15, 0, 1], [0., .3, 1], [0., 0., 1.6]])
        old = f3.point_hits(points, np.zeros(2), vectors)
        now = f3.point_hits(points[[2, 1, 0, 3]], np.zeros(2), vectors)
        self.assertEqual(old[:, 2].tolist(), [False, True, False, False])
        changes = f3.compare_sites(old[:, 0], old[:, 1], now[:, 0], now[:, 1], old[:, 1])
        self.assertEqual(np.flatnonzero(changes["newly_refuted_old_sites"]).tolist(), [0])
        self.assertEqual(np.flatnonzero(changes["lost_due_to_observed_motion"]).tolist(), [0])
        self.assertEqual(np.flatnonzero(changes["gained_due_to_observed_motion"]).tolist(), [2])
        with self.assertRaisesRegex(ValueError, "lost frozen"):
            f3.compare_sites(old[:, 1], old[:, 0], now[:, 0], now[:, 1], old[:, 1])

    def test_frozen_and_moving_same_decision_pose(self):
        geom = dict(origin=np.eye(4), axis=np.array([1., 0., 0.]),
                    active_center_half=np.array([[[0., 0., 1.], [.1, .1, .1]]]))
        model = dict(top_m=1., start_xy_m=[0., 0.])
        approach, hold, leave = [f3.dynamic_gaps(geom, model, np.zeros((1, 2)), s)[0] for s in (-1, 0, 1)]
        self.assertAlmostEqual(approach[0], hold[0])
        self.assertAlmostEqual(leave[0], hold[0])
        self.assertLess(approach.min(), 0)
        self.assertGreater(hold.min(), 0)
        self.assertGreater(leave[-1], hold[-1])

    def test_time_mask_and_no_visual_claim(self):
        row = dict(decision_frame=48, duration_s=1, hypothetical_only=True, verified_future_recheck=None,
                   remaining_control_latency_s=None, future_visibility="NOT_RECORDED",
                   seconds_to_first_penetration_at_decision=None, touch=None, penetration=None,
                   pre_touch_grid_k=list(range(1, 24)), a0_grid=[])
        events = dict(touch=dict(interval=None), penetration=dict(interval=None))
        part = dict(status="FREE", gap_m=[.1, .1], active_gap_m=[.1, .1], fixed_m=.15)
        clock = dict(grid=[])
        for k in range(1, 25):
            row["a0_grid"].append(dict(k=k, t_s=k/24, seconds_to_end=1-k/24, prefix=part,
                                       remaining_if_forced=part, physical_prefix_only=k < 24,
                                       usable_observation=None, slack_to_penetration_s=None))
            clock["grid"].append(dict(k=k, sim_s=k/24, continuous_prior_to_touch=k < 24,
                                      observation=None, slack_to_penetration_s=None,
                                      planned_body_xy_m=[0, 0] if k < 24 else None,
                                      part_translation_since_48_m=[0, 0, 0] if k < 24 else None))
        args = (np.zeros(2), np.zeros(2), np.full(1921, .1), 0.)
        result = f3.clock_audit(row, events, True, clock, *args)
        self.assertEqual(result["clear_nonterminal"], 23)
        self.assertIsNone(result["actionable_seconds"])
        with self.assertRaisesRegex(ValueError, "A0 reused"):
            f3.clock_audit(row, events, False, None, *args)
        row["a0_grid"][-1]["physical_prefix_only"] = True
        with self.assertRaisesRegex(ValueError, "prefix mask"):
            f3.clock_audit(row, events, True, clock, *args)

    def test_outside_has_no_gate_but_inside_requires_one(self):
        camera = np.eye(4)
        intrinsic = np.array([[1., 0., 1.], [0., 1., 1.], [0., 0., 1.]])
        args = (np.array([0., 0., -1.]), camera, intrinsic, np.ones((3, 3)),
                np.zeros((3, 3), dtype=int), 1)
        outside = dict(frame=0, front_facing=True, state="outside")
        center = np.array([0., 0., 1.])
        border = np.array([-1., 0., 1.])
        self.assertIsNone(f3.fixed_probe(outside, border, *args))
        with self.assertRaisesRegex(ValueError, "outside fixed projection"):
            f3.fixed_probe(dict(outside, passes_strict_gate=False), border, *args)
        with self.assertRaisesRegex(ValueError, "inside fixed projection"):
            f3.fixed_probe(outside, center, *args)
        inside = dict(outside, state="other_support", xy=[1, 1], center_instance=0,
                      center_depth_m=1., center_abs_dz_mm=0., center_distance_mm=0.)
        with self.assertRaisesRegex(ValueError, "missing pixel gate"):
            f3.fixed_probe(inside, center, *args)
        with self.assertRaisesRegex(ValueError, "fixed gate mismatch"):
            f3.fixed_probe(dict(inside, passes_strict_gate=False), center, *args)
        self.assertTrue(f3.fixed_probe(dict(inside, passes_strict_gate=True), center, *args))
        deeper = np.array([0., 0., 1.006])
        beyond = dict(inside, center_abs_dz_mm=6., center_distance_mm=6., passes_strict_gate=False)
        self.assertFalse(f3.fixed_probe(beyond, deeper, *args))

    def test_no_overwrite_or_false_success(self):
        with TemporaryDirectory() as path, patch.object(f3, "audit", return_value=dict(candidate_label_disagreements=1)):
            with self.assertRaisesRegex(ValueError, "discrepancies"):
                f3.main(path, "unused")
            self.assertFalse((Path(path) / "done.json").exists())
            with self.assertRaisesRegex(ValueError, "existing result"):
                f3.main(path, "unused")
