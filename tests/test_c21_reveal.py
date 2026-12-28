import unittest

import numpy as np

from experiments.E4_67C21_review.reveal import check_prefix, probe, sweep, update


class Reveal(unittest.TestCase):
    def setUp(self):
        self.path = np.array([[0., 0., 0.], [0., 0., 1.]])
        self.old = np.array([0., 0., 1.])
        self.k = np.array([[200., 0., 100.], [0., 200., 100.], [0., 0., 1.]])
        self.d = np.ones((480, 832))

    def sample(self, grid=False):
        return probe(self.old, self.path, np.eye(4), self.k, self.d, grid)

    def test_reproject_and_remaining_motion(self):
        # A horizontal world sweep requires local depth to point along world Y.
        self.path = self.path[:, [0, 2, 1]]
        self.old = self.old[[0, 2, 1]]
        pose = np.eye(4)
        pose[:3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
        r = probe(self.old, self.path, pose, self.k, self.d)
        self.assertEqual((r['state'], r['reads'], r['strict_hits']), ('support', 9, 9))
        self.assertEqual(update(r, 48, True), 'confirmed')
        self.assertEqual(update(r, 24, True), 'unresolved')
        self.assertEqual(update(r, 48, False), 'unresolved')
        self.assertFalse(sweep(self.old, self.path * .1)['strict'])
        self.assertFalse(sweep(np.zeros(3), self.path)['strict'])

    def test_mixed_occlusion_and_missing(self):
        self.d.fill(2.)
        self.assertEqual(update(self.sample(), 48, True), 'local_conflict')
        self.assertEqual(update(self.sample(True), 48, True, True), 'unresolved')
        self.d[101, 101] = 1.
        self.assertEqual(self.sample()['state'], 'ambiguous')
        self.d[100, 100] = .8
        self.assertEqual(self.sample()['state'], 'occluded')
        self.d[100, 100] = 0.
        self.assertEqual(self.sample()['state'], 'incomplete')

    def test_grid_edge_does_not_read_other_pixels(self):
        self.k[0, 2] = 0.
        self.assertEqual(self.sample()['reads'], 6)
        self.assertEqual(self.sample(True)['state'], 'grid_uncovered')
        self.k[0, 2] = -1.
        self.assertEqual(self.sample()['state'], 'outside')
        self.assertEqual(self.sample(True)['reads'], 0)

    def test_no_late_input_in_prefix_check(self):
        x = dict(K_rgb=self.k, camera_cv=np.tile(np.eye(4), (49, 1, 1)),
                 depth_m=np.ones(49), valid=np.ones(49, bool), t_s=np.arange(49))
        a = {k: val[:25].copy() for k, val in x.items()}
        x['depth_m'][25] += 1
        check_prefix(a, x)
        x['depth_m'][24] += 1
        with self.assertRaises(ValueError):
            check_prefix(a, x)
