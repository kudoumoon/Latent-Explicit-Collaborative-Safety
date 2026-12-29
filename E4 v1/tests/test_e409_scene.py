"""Disjoint fixture only. No registered E4.09 layout is rendered."""
import json
import unittest

import numpy as np

from experiments.E2_15_cover.run import observations
from experiments.E4_09_recheck import scene
from wms.directed import DirectedMemory


def snapshot(frames):
    memory = DirectedMemory('pose')
    direction = np.array([1., 0., 0.])
    for obs in observations(memory, frames):
        eye = obs.camera_to_world[:3, 3]
        if obs.tick and not np.array_equal(eye, previous):
            direction = (eye-previous)/np.linalg.norm(eye-previous)
        memory.update(obs, direction)
        previous = eye
    return memory.snapshot()


class RecheckTests(unittest.TestCase):
    def test_paths_and_end_states(self):
        paths = scene.paths()
        np.testing.assert_array_equal(paths['plus'][-1], paths['minus'][-1])
        for world in scene.WORLDS:
            m = scene.generate(111, world)
            json.dumps(m, allow_nan=False)
            self.assertEqual(m['poses'][-1], [0., 0., 150.])
            self.assertEqual(len(m['solids']), 13)
            gaps = scene.truth(m, paths)
            for cid, value in gaps.items():
                if world == 'contact':
                    self.assertAlmostEqual(value, 0.)
                elif world in ('empty', 'static') or (world.startswith('single_') and
                                                     world != 'single_' + cid):
                    self.assertGreater(value, .001)
                else:
                    self.assertLess(value, -.001)
        self.assertNotEqual(scene.generate(111, 'A')['poses'], scene.generate(112, 'A')['poses'])

    def test_blind_pair_and_braking(self):
        a, b = [scene.generate(111, w) for w in ('blind_A', 'blind_B')]
        self.assertEqual(a['solids'][:9], b['solids'][:9])
        self.assertNotEqual(a['solids'][-1], b['solids'][-1])
        for i, end in ((1, 11), (2, 8)):
            ys = np.array([boxes[i][1] for boxes in a['solids']])
            step = ys[1]-ys[0]
            self.assertAlmostEqual(ys[end+1]-ys[end], .5*step)
            np.testing.assert_allclose(np.diff(ys[end+1:]), 0.)
        for f, g in zip(scene.render(a), scene.render(b)):
            for k in f:
                self.assertEqual(f[k].tobytes(), g[k].tobytes())

    def test_observed_free_then_occupied(self):
        baseline = scene.render(scene.generate(111, 'A'))
        for world, expected_x in [('A', (.45, .90)), ('B', (.90, .45))]:
            m = scene.generate(111, world)
            frames = scene.render(m)
            self.assertEqual(len(frames), 13)
            self.assertEqual(frames[0]['depth'].shape, (60, 80))
            np.testing.assert_array_equal(frames[0]['K'][:2, 2], [40., 29.])
            if world == 'B':
                self.assertFalse(np.array_equal(frames[0]['depth'], baseline[0]['depth']))
            for k in baseline[-1]:
                np.testing.assert_array_equal(baseline[-1][k], frames[-1][k])
            state = snapshot(frames)
            for (cid, path), x in zip(scene.paths().items(), expected_x):
                self.assertEqual(state.query(cid, path)['decision'], 'PASS')
                p = np.array([x, path[1, 1], 1.05])
                cell = np.rint(p/.15).astype(int)
                sources = state.free[np.all(state.free['cell'] == cell, axis=1)]
                self.assertEqual(len(sources), 1)
                tick = int(sources[0]['t'])
                occupied = lambda b: np.all(p >= b[:3]) and np.all(p <= b[3:])
                self.assertFalse(any(map(occupied, m['solids'][tick])))
                self.assertTrue(any(map(occupied, m['solids'][-1])))

    def test_obstructed_prefix(self):
        m = scene.generate(111, 'A')
        m['solids'][3][1] = [-.70, -.02, 0., -.50, .02, 1.2]
        with self.assertRaisesRegex(ValueError, 'executed motion'):
            scene.truth(m, scene.paths())
