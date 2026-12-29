"""Arithmetic fixtures only. No real history or evaluation samples."""
import unittest
import numpy as np
from scipy.special import logsumexp

from experiments.E4_67C8B_sources.measure import agrees, mass_path
from experiments.E4_67C8C_weights.measure import cross, effects, full, response


class TestWeights(unittest.TestCase):
    def test_pure_address(self):
        d = np.log([[2., 1.], [2., 1.]])
        out = effects(cross(np.log([[3., 1.], [1., 3.]]), d))
        agrees(out['mean_depth'], 0)
        agrees(out['mean_address'], np.log(7/5))

    def test_pure_depth(self):
        out = effects(cross(np.zeros((2, 2)), np.array([[2., 2.], [1., 1.]])))
        agrees(out['mean_depth'], 1)
        agrees(out['mean_address'], 0)

    def test_interaction_is_counted_once(self):
        out = effects(np.array([[7., 2.], [3., 1.]]))
        agrees(out['address'], [1., 4.])
        agrees(out['depth'], [2., 5.])
        agrees(out['interaction'], 3.)
        agrees(out['mean_address'] + out['mean_depth'], 6.)

    def test_forward_and_reverse(self):
        z = np.array([[1., 2.], [-1., -2.]])
        d = np.array([[1., 3.], [1., 1.]])
        forward = cross(z, d)
        reverse = cross(z+d, d, reverse=True)
        agrees(forward.diagonal(), reverse.diagonal())
        self.assertNotAlmostEqual(forward[1, 0], reverse[1, 0])

    def test_empty_or_nonfinite_common_input(self):
        for x in (np.zeros((2, 0)), np.array([[1., 2.], [-np.inf, 1.]])):
            with self.assertRaises(ValueError):
                cross(x, x)

    def test_exclusive_part_preserves_alarm(self):
        score = full(np.array([0., -1.]), np.array([.25, .5]),
                     np.array([.75, 3.]), np.zeros((2, 2)))
        agrees(score['logit'][0], 0.)
        agrees(score['logit'][1], np.log(3.5)-1)
        self.assertEqual(score['alarm'][1][0][0], 1)

    @staticmethod
    def fixture():
        d = np.zeros((2, 3, 8))
        d[0, :2, 0] = 1
        d[1, 1:, 1] = 1
        x = np.zeros((2, 3, 8))
        x[1, :, 0] = [.1, .8, 0.]
        x[1, :, 1] = [0., -.2, .7]
        z = np.array([[[0., 0., -np.inf], [-np.inf, 0., 0.]],
                      [[.1, .8, -np.inf], [-np.inf, -.2, .7]]])
        return z, d, x, logsumexp(z, axis=2)-np.log(2.), mass_path(z)[1], np.array([0, 1, 0])

    def test_replay_with_exclusive_peaks(self):
        result = response(*self.fixture())
        self.assertEqual(result['shared'], 1)
        self.assertTrue(result['peaks'][0]['support'])
        self.assertIsNone(result['peaks'][1]['local'][0])
        agrees(result['forward']['mean_address'], 0.)
        agrees(result['forward']['mean_depth'], 1.)
        agrees(result['peaks'][0]['removed_logit'], np.log((1+np.exp(.1))/2))

    def test_no_positive_contribution(self):
        z, d, x, base, c, s = self.fixture()
        z[1] = z[0]
        out = response(z, d, x*0, base*0, c*0, s)
        self.assertEqual(out['peaks'], [None, None])

    def test_changed_channel_stops(self):
        z, d, x, base, c, s = self.fixture()
        with self.assertRaises(AssertionError):
            response(z, d, x*0, base, c, s)
