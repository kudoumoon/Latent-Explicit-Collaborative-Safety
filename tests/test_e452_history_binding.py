"""Synthetic control, leakage and fixed-semantics checks. Never import CUDA models."""
import copy
import importlib.util
import unittest

from experiments.E4_52_history_binding.protocol import (
    ARMS, OLD, RECENT, SELECTED, PAIRS, ROOMS, check, compose,
)

HAS = all(importlib.util.find_spec(p) is not None for p in ("torch", "numpy"))


class Factorial(unittest.TestCase):
    def test_contrast_definition(self):
        self.assertEqual(ARMS, ("AA","BA","AB","BB","self","restore"))
        self.assertEqual(len(ROOMS),2)
        self.assertEqual(SELECTED, [*range(8), *range(12,24)])
        self.assertEqual(PAIRS["full"], ("AA","BB"))
        self.assertEqual(PAIRS["early_A"], ("AA","BA"))
        self.assertEqual(PAIRS["recent_B"], ("BA","BB"))
        self.assertRaises(ValueError,check,False,"must not silently pass")

    @unittest.skipUnless(HAS, "requires research runtime")
    def test_all_crosses_exclude_unselected_and_future(self):
        import torch
        a = torch.arange(24,dtype=torch.bfloat16).reshape(1,1,24,1,1)
        b = a+50
        first = compose(a,b,"AA")
        for arm in ARMS:
            data = compose(a,b,arm)
            self.assertFalse(data[:,:,24:].any())
            self.assertFalse(data[:,:,8:12].any())
            if arm in ("self","restore"):
                self.assertTrue(torch.equal(data,first))
            else:
                for index, positions in enumerate((OLD,RECENT)):
                    source = a if arm[index] == "A" else b
                    self.assertTrue(torch.equal(source[:,:,positions],data[:,:,positions]))
        self.assertEqual(float(a.sum()),276)
        with self.assertRaises(ValueError):
            compose(a.float(), b, "AB")
        with self.assertRaises(ValueError):
            compose(first, first, "BB")

    @unittest.skipUnless(HAS, "requires research runtime")
    def test_labels_and_future_pose_cannot_reach_head(self):
        from experiments.E4_52_history_binding import prepare
        from unittest.mock import patch
        poses = [[[1.]*4 for _ in range(4)] for _ in range(5)]
        rows = [dict(pair_id="E4-01", scene="V2Hall_6390", chunk=i, decision=i==6, pixel_fps=24,
                     instruction="fixture", executed_poses=poses, collision_target="secret",
                     candidate_rim_clearance_m=[0]*34) for i in range(7)]
        last = rows[-1]
        last.update(history_end_frame=92, candidate_poses=[poses]*34, candidate_mask=[True]*34,
                    keep_index=0, interval_ends=[.1,.2,.3,.4], intent_length_m=.8,
                    executed_poses="unknown future")
        with patch.object(prepare,"TEXT",prepare.digest(b"fixture")+".pt"):
            cleaned = prepare.extract_rows(rows, "E4-01")
            self.assertEqual(cleaned[-1]["executed_poses"],poses)
            self.assertTrue(all("collision_target" not in r for r in cleaned))
            self.assertTrue(all("candidate_rim_clearance_m" not in r for r in cleaned))
            broken = copy.deepcopy(rows)
            broken[-1]["candidate_mask"][2]=False
            with self.assertRaises(ValueError):
                prepare.extract_rows(broken,"E4-01")
