"""Independent revisit fixtures. No E4.02 or E4.15 registered seeds."""
import json
import unittest

import numpy as np

from experiments.E4_02_history import scene as base
from experiments.E4_15_revisit import scene


class RevisitTests(unittest.TestCase):
    def test_positions_and_clearance(self):
        self.assertEqual(scene.SEEDS, tuple(range(41501, 41513)))
        self.assertEqual(scene.WORLDS, ('O', 'L', 'R', 'B'))
        geometry = scene.geometry(861)
        json.dumps(geometry, allow_nan=False)
        self.assertGreater(geometry['gap_m'], .001)
        for side, sign in [('left', -1), ('right', 1)]:
            xs = scene.positions(side)
            np.testing.assert_allclose(xs, sign*.46*np.sin(np.pi*np.arange(17)/16)**2, atol=1e-15)
            np.testing.assert_array_equal(xs[::4], sign*np.array([0., .23, .46, .23, 0.]))
            np.testing.assert_array_equal(xs, xs[::-1])
            # The return covers exactly the same interval as the outbound
            # segment. E4.02's reference takes just its two endpoints.
            path = np.array([[xs[0], 0., 1.], [xs[8], 0., 1.]])
            for world in ('O', 'L', 'R'):
                expected = base._truth(base._room(861, world), path)
                self.assertEqual(expected['state'], 'FREE')
                self.assertAlmostEqual(geometry['gaps_m'][world][side], expected['gap_m'])
            self.assertAlmostEqual(geometry['gaps_m']['B'][side], geometry['near_x']-.46-.20)
        with self.assertRaises(ValueError):
            scene.positions('up')

    def test_history_is_original_or_both_halves(self):
        both = scene.history(862, 'B')
        self.assertEqual(both.shape, (13, 480, 832, 3))
        self.assertEqual(both.dtype, np.uint8)
        for world in ('O', 'L', 'R'):
            observed = scene.history(862, world)
            self.assertTrue(np.array_equal(observed, base.render(862, world)))
            if world == 'O':
                self.assertTrue(np.array_equal(both[[0, 12]], observed[[0, 12]]))
                self.assertFalse(np.array_equal(both[6], observed[6]))
            else:
                half = slice(0, 416) if world == 'L' else slice(416, 832)
                self.assertTrue(np.array_equal(both[:, :, half], observed[:, :, half]))

    def test_revisit_only_sees_matching_slab(self):
        current = scene.history(863, 'O')[-1].copy()
        for side, target, other in [('left', 'L', 'R'), ('right', 'R', 'L')]:
            empty = scene.future(863, 'O', side)
            actual = scene.future(863, target, side)
            self.assertTrue(np.array_equal(empty, scene.future(863, other, side)))
            self.assertTrue(np.array_equal(actual, scene.future(863, 'B', side)))
            self.assertEqual(actual.shape, (17, 480, 832, 3))
            self.assertEqual(actual.dtype, np.uint8)
            for frames in (actual, empty):
                self.assertTrue(np.array_equal(frames[0], current))
                self.assertTrue(np.array_equal(frames[-1], current))
                self.assertTrue(np.array_equal(frames, frames[::-1]))
            self.assertFalse(np.array_equal(empty[8], actual[8]))
            # At eye height every changed column falls in the analytic
            # angular footprint of the finite lateral slab.
            room = base._room(863, target)
            dx, _, _ = base._rays(832, 480)
            visible = room.side*dx[0]*room.end >= room.near-.46
            changed = np.any(empty[8] != actual[8], axis=(0, 2))
            np.testing.assert_array_equal(changed, visible)

    def test_world_space_texture(self):
        room = base._room(864, 'O')
        tex = base._textures(864)
        dx, dz, _ = base._rays(832, 480)
        frame = scene.future(864, 'O', 'right')[8]
        for v, u in [(239, 416), (182, 380), (227, 473)]:
            x = abs(.46 + dx[0, u]*room.front)
            z = 1 + dz[v, 0]*room.front
            expected = tex[0, int(np.floor(z*128)) % 256, int(np.floor(x*128)) % 256]
            np.testing.assert_array_equal(frame[v, u], expected)
