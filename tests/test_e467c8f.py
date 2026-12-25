import unittest
import numpy as np

from experiments.E4_67C8F_sources.run import (ordered, outcome, readouts, recent_start, review,
                                              shortlist)
from experiments.E4_67C8D_channels.measure import frozen_scores


class Retrieval(unittest.TestCase):
    def test_ties_and_budget(self):
        values = np.array([3., 3., -np.inf, -1.])
        self.assertEqual(ordered(values), [0, 1, 3])
        self.assertEqual(ordered(values, True), [0, 1])
        s = {'joint': values, 'C2_CG': np.array([1., 0., 0., 0.])}
        self.assertEqual(shortlist(s, 0, 2)['mix'], [0])
        self.assertEqual(shortlist(s, 1, 2)['mix'], [1])
        self.assertEqual(shortlist(s, 2, 2)['C2_CG'], [])
        self.assertEqual(recent_start(5*390), 2*390)

    def test_missing_and_unobserved(self):
        hist = np.zeros((3, 82))
        hist[0, 81] = hist[1, 80] = hist[2, 3] = 1
        rays = np.zeros((3, 80))
        rays[2, 3] = 1
        points = np.array([False, False, True])
        for ids in ([], [0]):
            z = outcome(ids, review(ids, rays, hist), points)
            self.assertFalse(z['hit'] or z['any'] or z['positive'])
            self.assertEqual(z['pick'], -1)
        z = review([0, 1], rays, hist)
        self.assertEqual(z['pick'], 1)
        ids = [0, 1, 2]
        self.assertTrue(outcome(ids, review(ids, rays, hist), points)['hit'])
        with self.assertRaises(ValueError):
            review([1, 1], rays, hist)

    def test_tie_prefers_original(self):
        hist = np.eye(2, 82)
        self.assertEqual(review([1, 0], np.ones((2, 80)), hist)['pick'], 1)

    def test_score_interventions(self):
        d = np.zeros((34, 390, 8), dtype=np.int16)
        d[:, :2, :2] = [[2, 0], [1, 1]]
        d[1] = 0
        h = np.zeros((390, 8))
        h[:2, 1] = 3.
        x = dict(d=d, h=h, cam=h*0, bias=np.zeros(34))
        l, _, s = frozen_scores(h, x['cam'], d, x['bias'])
        base = dict(joint=l, joint_source=s, mask=d.sum(2)>0, geometry_source=s, vae_source=s)
        scores, logits, top = readouts(x, base)
        self.assertEqual(scores['joint'][0, 0], scores['anchor'][0, 0])
        self.assertEqual(scores['joint'][0, 1], scores['midpoint'][0, 1])
        self.assertIsNone(logits['original'][1])
        self.assertEqual(top['anchor'][0], 0)
