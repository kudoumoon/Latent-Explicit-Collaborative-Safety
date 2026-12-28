import unittest

import numpy as np

from experiments.E4_67C19_validity import transfer as t


class SensorTest(unittest.TestCase):
    def test_hidden_and_all(self):
        world, _ = t.bridge.setup(1)
        _, dep, old = t.bridge.c4.frame(world, 4, 'static')
        pose = world.poses[4]
        loc = t.bridge.c4.targets(old, pose, world.axes)
        ids = np.stack([t.d.slate(x) for x in loc])
        result = t.coarse(dep, t.bridge.visibility(None)[8], pose, world.axes, ids)
        expected = np.array([t.d.coarse(dep[None], pose[None], axis, block)[0]
                             for axis, block in zip(world.axes, ids, strict=True)])
        np.testing.assert_array_equal(result, expected)
        self.assertGreater(int(result.sum()), 0)
        ok = t.bridge.visibility(0)[8]
        observed = t.coarse(dep, ok, pose, world.axes, ids)
        np.testing.assert_array_equal(observed, t.coarse(np.where(ok, dep, np.nan), ok,
                                                       pose, world.axes, ids))
