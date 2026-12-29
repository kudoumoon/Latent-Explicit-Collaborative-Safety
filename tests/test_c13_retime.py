"""C13-F. Synthetic checks with no development archive or model files."""
import unittest

import numpy as np

from experiments.E4_67C13_applicability import retime as rt


class TestRetime(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[200., 0., 311.5], [0., 200., 179.5], [0., 0., 1.]])
        self.pose = np.tile(np.eye(4), (49, 1, 1))
        self.pose[:, 0, 3] = np.linspace(-.16, 0., 49)
        self.t = np.arange(49)/24
        self.a = np.array([[.3, 0., 1.], [.7, 0., .8], [0., 0., 0.]])

    def test_fixed_clock_and_independence(self):
        ref = rt.ray.addresses(self.k, self.pose, self.t, self.a)
        for sign in (0, 1, -1):
            r = rt.addresses(self.k, self.pose, self.t, self.a, sign)
            rev = rt.addresses(self.k, self.pose, self.t, self.a[::-1], sign)
            for k, v in vars(ref).items():
                other = getattr(r, k)
                if not sign:
                    np.testing.assert_array_equal(other, v)
                np.testing.assert_array_equal(other[:, -1], v[:, -1])
                np.testing.assert_array_equal(other[-1], v[-1])
                np.testing.assert_array_equal(other, getattr(rev, k)[::-1])
            # z at the midpoint shifts equally for all velocities and past slots.
            change = sign*self.a[:, 2, None, None]/(2*np.pi)
            np.testing.assert_allclose(r.z[:, 1], ref.z[:, 1]+change, atol=1e-15, rtol=0)

    def test_readout_matches_full_forward_difference(self):
        maps = {k: np.arange(12*30*52*16, dtype=float).reshape(12, 30, 52, 16)/1e5
                for k in rt.content.BLOCKS if k != 'position'}
        depth = np.broadcast_to(np.float32(1.), (49, 360, 624))
        early, late = [rt.query(rt.addresses(self.k, self.pose, self.t, self.a, sign),
                                maps, depth) for sign in (1, -1)]
        delta = {k: early[k]-late[k] for k in early}
        for k in ('rays', 'position', 'H_1051', 'pool_1051'):
            self.assertTrue(delta[k].any())
        rng = np.random.default_rng(5)
        weights = {}
        for k, width in rt.WIDTHS.items():
            if k not in delta:
                early[k] = late[k] = rng.normal(size=(3, width))
            scale = weights['scale_'+k] = rng.normal(size=(2, width))
            scale[1, ::7] = 0.
        for key, cols in rt.DESIGNS.items():
            weights[key] = rng.normal(size=1+sum(rt.WIDTHS[k] for k in cols))
        g = rng.normal(size=212+rt.WIDTHS['rays'])
        scores = rt.readout(delta, weights, g)
        self.assertEqual(len(scores), 53)
        self.assertTrue(all(v[-1] == 0. for v in scores.values()))
        np.testing.assert_allclose(scores['G'], delta['rays'] @ g[212:], atol=1e-12, rtol=0)
        for key, cols in rt.DESIGNS.items():
            if 'position' not in cols:
                continue
            w = weights[key]

            def forward(data):
                blocks = []
                for k in cols:
                    mean, scale = weights['scale_'+k]
                    blocks.append((data[k]-mean)*scale)
                return w[0]+np.concatenate(blocks, axis=-1) @ w[1:]

            np.testing.assert_allclose(scores[key], forward(early)-forward(late),
                                       atol=1e-12, rtol=0)
            if key.endswith(('1051', '2027')):
                swapped = dict(late, **{cols[-1]: early[cols[-1]]})
                np.testing.assert_allclose(scores['only_'+key], forward(swapped)-forward(late),
                                           atol=1e-12, rtol=0)
