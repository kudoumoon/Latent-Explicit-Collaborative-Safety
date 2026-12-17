import unittest

import numpy as np

from experiments.E4_02_history.scene import _room
from experiments.E4_11_return.protocol import GRID, SIDES, codes, last, positions, view


class ReturnPaths(unittest.TestCase):
    def test_matching_and_discrete_directions(self):
        for side, labels in zip(SIDES, ([36, 27, 36, 0], [27, 36, 27, 0]), strict=True):
            for cm in GRID:
                x = positions(side, cm)
                np.testing.assert_array_equal(x[-2:], [0., 0.])
                self.assertAlmostEqual(np.abs(np.diff(x, prepend=0)).sum(), 1.60)
                self.assertEqual(codes(side, cm), labels)
                np.testing.assert_allclose(view(side, cm)[0, :, 0, 3], -.4*x)
            self.assertEqual(codes(side, 92), [labels[0]]*4)
            with self.assertRaises(ValueError):
                view(side, 60)

    def test_endpoint_and_intermediate_collision(self):
        for seed in range(40201, 40213):
            for world in ('L', 'R'):
                room = _room(seed, world)
                for side in SIDES:
                    for cm in GRID:
                        x = room.side * positions(side, cm)
                        self.assertTrue(np.all(x < room.near))
                        self.assertTrue(np.all(x[-2:] + .2 < room.near))
                        self.assertEqual(x.max() + .2 > room.near,
                                         (side[0].upper() == world) == (cm == 62))

    def test_last_time(self):
        a = np.broadcast_to(np.arange(6240)[None, :, None], (1, 6240, 2048))
        self.assertEqual(last('27', a)[0, 0, 0], 4680)
        b = np.broadcast_to(np.arange(4)[None, None, :, None, None], (1, 32, 4, 30, 52))
        self.assertTrue((last('output', b) == 3).all())
        with self.assertRaises(ValueError):
            last('27', b)
