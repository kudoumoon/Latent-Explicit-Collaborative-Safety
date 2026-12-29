from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.E4_68F_relations import locality as loc


class Locality(unittest.TestCase):
    def test_nonempty_exact_frame_before_spatial_collapse(self):
        action = np.array([[[.3, 0, 0], [0, 0, 0], [.2, 0, 0], [0, .2, 0]]])
        y = np.ones((1, 4), bool)
        src = np.array([[0, 0, 24, 9], [0, 1, 43, 5], [0, 2, 24, 9],
                        [0, 3, 36, 9], [0, 0, 36, 17]])
        pairs = loc.roster(action, y, src)
        self.assertEqual(loc.opportunities(pairs), dict(
            pairs49=6, disjoint49=5, available=3, missing=3, overlap=1, disjoint=2,
            spatial=0, overlap_after_dropping_time=2, equal_alt=1))
        src[3, -1] = 8
        self.assertEqual(loc.opportunities(loc.roster(action, y, src))['spatial'], 2)
        y[0, 2] = False
        with self.assertRaises(ValueError):
            loc.roster(action, y, src)

    def test_cross_removes_shared_address_and_action_offsets(self):
        pair = dict(h=0, parent=1, a=0, b=1, sa=[0, 1], sb=[2], spatial=True, equal=False)
        scores = np.array([[[2, 2, 3, 0, 1, 0], [10, 10, 11, 8, 9, 8]]], float)
        r = loc.measure(pair, scores, loc.top_four(scores))
        self.assertAlmostEqual(r['cross'], 0.)
        self.assertFalse(r['both_prefer'])
        scores[0, 0, :2] += 2
        r = loc.measure(pair, scores, loc.top_four(scores))
        self.assertAlmostEqual(r['cross'], 2.)
        self.assertTrue(r['both_prefer'])
        self.assertTrue(r['exclusive1'])
        self.assertTrue(r['both4'])
        self.assertFalse(r['exclusive4'])
        self.assertEqual(r['other4'], 2)
        self.assertEqual(loc.grouped([r])['equal_alt']['n'], 0)
        self.assertIsNone(loc.summarize([])['margin'])

    def test_full_grid_own_avoidance_and_shared_shortcut(self):
        pair = dict(h=0, parent=1, a=0, b=1, sa=[0], sb=[1], spatial=True, equal=True)
        scores = np.array([[[3, 0, 2, 2, 2, 1], [0, 3, 2, 2, 2, 1]]], float)
        r = loc.measure(pair, scores, loc.top_four(scores))
        self.assertTrue(r['exclusive4'])
        scores[0, :, 2:] = 5
        r = loc.measure(pair, scores, loc.top_four(scores))
        self.assertTrue(r['both_prefer'])
        self.assertEqual(r['own4'], 0)
        self.assertFalse(r['exclusive4'])
        scores[0, :, :2] = [[0, 3], [3, 0]]
        r = loc.measure(pair, scores, loc.top_four(scores))
        self.assertEqual(r['cross'], -6)

    def test_geometry_uses_only_observations_and_no_overwrite(self):
        shape = (39, 49, 30, 52)
        bank = np.zeros((39, 34, 3))
        bank[:, 2, 0] = bank[:, 3, 1] = 1
        obs = dict(z=np.ones(shape, np.float32), valid=np.zeros(shape, bool), action=bank,
                   k=np.tile(np.eye(3), (39, 1, 1)), pose=np.tile(np.eye(4), (39, 49, 1, 1)))
        prior = loc.distance_prior(obs)
        self.assertEqual(prior.shape, (39, 34, 5, 30, 52))
        self.assertTrue((prior == -4.).all())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'done.json'
            path.write_bytes(b'unchanged')
            with self.assertRaises(FileExistsError):
                loc.main(root, None, None, 'test', None)
            self.assertEqual(path.read_bytes(), b'unchanged')


if __name__ == '__main__':
    unittest.main()
