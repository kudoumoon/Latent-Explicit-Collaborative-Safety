import unittest
import numpy as np

from experiments.E4_67C4_safety.change import summarize, patch
from experiments.E4_67C4_safety.fixtures import world, scene
from experiments.E4_67C4_safety.physical import recent


class Probe(unittest.TestCase):
    def test_balanced(self):
        states = [[0., 0.], [1., 0.], [0., 1.], [1., 0.], [0., .5]]
        z = summarize([dict(seen=True, scores=dict(H=v)) for v in states]*18)['H']
        self.assertEqual(z['other']['wins'], 36)
        self.assertEqual(z['color']['rate'], .75)
        self.assertEqual(z['color']['thin'], .75)
        a = np.zeros((2, 480, 832), np.uint8)
        a[1, :32, :32] = 250
        np.testing.assert_array_equal(patch(a, [0, 1]), [250, 0])

    def test_recent(self):
        w = world(26, .6, False, True)
        dep = np.stack([scene._render(w, i, 80, 60)[1] for i in range(13)])
        s = recent(dep, w.poses @ np.diag([1., -1., -1., 1.]))
        self.assertEqual((s.tick, s.seconds), (5, 12.))
