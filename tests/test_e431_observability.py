"""Synthetic CPU fixtures only. No full E4.15 or E4.31 run."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


# The archived scene shares the implicit experiments namespace. Do not
# leave its search path active for unrelated test modules.
sys.path.append(str(Path(__file__).resolve().parents[1] / 'E4 v1'))
try:
    from experiments.E4_31_observability import run
finally:
    sys.path.pop()


class TestObservability(unittest.TestCase):
    def setUp(self):
        self.room = run.scene.base.Room(.6951, .433, 1.8, 1.85, 2.4, 0)
        # Keep only a few true pixel centres, including both edges of the image.
        dx, dz, _ = run.scene.base._rays(832, 480)
        self.rays = dx[:, [0, 170, 175, 184, 647, 656, 661, 831]], dz[[0, 239, 240, 479]]
        self.tex = np.broadcast_to(np.arange(5, dtype=np.uint8)[:, None, None, None],
                                   (5, 256, 256, 3))

    def panel(self, side, other):
        """Independent E4.15 RGB reference for the tiny fixture."""
        sign = run.scene._SIGN[side]
        slabs = (-sign,) if other else ()
        hashes = [sha256(), sha256()]
        changed = []
        for x in run.scene.positions(side):
            pair = [run.scene._frame(self.room, walls, x, *self.rays, self.tex)[0]
                    for walls in (slabs, slabs + (sign,))]
            for h, rgb in zip(hashes, pair, strict=True):
                h.update(rgb.tobytes())
            changed.append(int(np.any(pair[0] != pair[1], axis=-1).sum()))
        ref = {'0': dict(rgb=hashes[0].hexdigest()),
               '1': dict(rgb=hashes[1].hexdigest(), changed=changed)}
        return dict(future={side: ref}, past={w: dict(rgb=w) for w in run.scene.WORLDS})

    def test_solid_unsigned_distance_and_opposite_slab(self):
        # Interior points of the solid attain zero axis-to-solid distance.
        cases = [(-.35, .92, 0., True, False, -.2),
                 (.22, .92, 0., True, True, .02),
                 (-.35, .66, .55, False, False, .5),
                 (-.35, .66, .55, False, True, self.room.near-.2),
                 (-.35, .66, .55, True, True, np.hypot(.0351, .117)-.2)]
        for *args, expected in cases:
            with self.subTest(args=args):
                exact = run.gap(self.room, *args)
                sampled = run.discrete(self.room, *args)
                self.assertAlmostEqual(exact, expected)
                self.assertGreaterEqual(sampled-exact, -1e-12)
                self.assertLessEqual(sampled-exact, run.TOL)

    def test_peak_is_not_the_midpoint(self):
        t = run.peak()
        self.assertTrue(7.5 < t < 7.75)
        self.assertGreater(run.motion(t)-run.motion(7.5), run.TOL)
        self.assertGreater(run.motion(t), run.motion(t+1e-4))
        self.assertGreater(run.motion(t), run.motion(t-1e-4))
        np.testing.assert_allclose([run.motion(i) for i in range(17)],
                                   run.scene.positions('right'), atol=1e-15, rtol=0.)

    def test_anchored_paths_have_layout_denominators(self):
        with patch.object(run.scene.base, '_room', return_value=self.room):
            panel = dict(geometry=run.scene.geometry(0))
            movement = run.movement(0, panel, run.peak())
        self.assertEqual(len(movement['cases']), 8)
        self.assertGreater(movement['command_gap'], run.EPS)
        self.assertLess(movement['perturbed_gap'], -run.EPS)
        for case in movement['cases']:
            wall = case['world'] in ('B', case['side'][0].upper())
            self.assertEqual(case['delta_m'] < 0., wall)
        report = run.summarize([], [movement], run.peak())
        self.assertEqual(report['subframe_unsafe_layouts'], 1)
        self.assertEqual(report['reverse_denominator'], 0)
        self.assertIsNone(report['reverse_rate'])
        json.dumps([movement, report], allow_nan=False)

    def test_reference_and_visible_witness_both_directions(self):
        for side in run.scene.SIDES:
            for other in (0, 1):
                with self.subTest(side=side, other=other), patch.object(
                        run.scene.base, '_room', return_value=self.room):
                    row = run.assay(0, side, other, self.tex, self.panel(side, other), self.rays)
                    self.assertTrue(row['reference_ok'] and row['distance_ok'])
                    self.assertTrue(row['indistinguishable'] and row['positive'])
                    self.assertEqual(row['history_rgb'], 'B' if other else side[0].upper())
                    self.assertEqual(row['changed_pixels']['original_short'], [[0]*3]*17)
                    self.assertEqual(row['hashes'][0], row['hashes'][1])
                    self.assertNotEqual(row['hashes'][0], row['hashes'][2])
                    witness = row['witness']
                    x, y, z = witness['xyz']
                    sign = run.scene._SIGN[side]
                    self.assertAlmostEqual(sign*x, self.room.near)
                    self.assertAlmostEqual((x-sign*.46)/y, self.rays[0][0, witness['col']])
                    self.assertAlmostEqual((z-1.)/y, self.rays[1][witness['row'], 0])
                    self.assertLess(witness['clearance'], -run.EPS)
                    json.dumps(row, allow_nan=False)

    def test_missing_point_is_not_evidence_of_free_space(self):
        frame = run.render(self.room, .46, 1, None, True, self.rays, self.tex)
        self.assertIsNone(run.visible_witness(frame, self.rays, .46, 1))

    def test_stale_reference_retains_failure(self):
        panel = self.panel('left', 1)
        panel['future']['left']['1']['rgb'] = 'stale'
        with patch.object(run.scene.base, '_room', return_value=self.room):
            row = run.assay(0, 'left', 1, self.tex, panel, self.rays)
        self.assertFalse(row['reference_ok'])
        self.assertEqual(run.summarize([row], [], run.peak())['failures'],
                         [dict(seed=0, side='left', other=1, failed=['reference_ok'])])

    def test_channel_differences_are_pixel_counts(self):
        frame = run.render(self.room, .46, 1, -.35, False, self.rays, self.tex)
        other = [x.copy() for x in frame]
        other[0][0, 0] = np.nextafter(other[0][0, 0], np.inf)
        other[1][0, :2] = -1
        other[2][0, :3, :] = 255
        self.assertEqual(run.differences(frame, other), [1, 2, 3])
