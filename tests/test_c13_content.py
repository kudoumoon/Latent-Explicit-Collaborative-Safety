"""Single-history C13-B fixtures without archive data or fitted models."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C13_applicability import content


class TestContent(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[200., 0., 311.5], [0., 200., 179.5], [0., 0., 1.]])
        self.pose = np.tile(np.eye(4), (49, 1, 1))
        self.t = np.arange(49)/24
        self.a = np.array([[0., 0., 1.], [.7, 0., .8], [0., 0., 0.]])
        self.grid = np.arange(12*30*52*16, dtype=np.float64).reshape(12, 30, 52, 16)

    def query(self, a):
        r = content.addresses(self.k, self.pose, self.t, a)
        return content._query(r, {'a': self.grid, 'b': -self.grid})

    def test_independent_candidates_and_slot_halves(self):
        out = self.query(self.a)
        np.testing.assert_array_equal(out['b'], -out['a'])
        for index in ([2, 0, 1], [1], [2, 2, 0]):
            other = self.query(self.a[index])
            for k in out:
                np.testing.assert_array_equal(other[k], out[k][index])
        # Static velocity, central displacement, same tile for every arrival.
        x = out['a'].reshape(3, 2, 9, 2, 16)
        for arrival in range(2):
            for half in range(2):
                cells = self.grid[6*half:6*half+6, 15, 26]
                np.testing.assert_array_equal(x[0, arrival, 4, half], cells.mean(0))
        self.assertFalse(x[2, :, 4].any())  # STOP, static probe behind near cut.
        self.assertTrue(out['a'][2].any())  # STOP still has moving probes.

    def test_pool_axes_and_absent_addresses(self):
        r = content.addresses(self.k, self.pose, self.t, self.a)
        out = self.query(self.a)
        x = out['a'].reshape(3, 2, 9, 2, 16)
        pos = out['position'].reshape(3, 2, 9, 2, 4)
        for i, arrival, v, half in np.ndindex(x.shape[:-1]):
            ref = np.zeros(16)
            seen = 0
            for j in range(2*arrival, 2*arrival+2):
                for t in range(6*half, 6*half+6):
                    idx = (i, j, v, t)
                    if r.visible[idx]:
                        ref += self.grid[t, r.row[idx]//12, r.col[idx]//12]
                        seen += 1
            np.testing.assert_allclose(x[i, arrival, v, half], ref/12, atol=1e-10, rtol=0)
            self.assertAlmostEqual(pos[i, arrival, v, half, 0], seen/12)
        support = pos[..., 0]
        self.assertTrue(((support > 0.) & (support < 1.)).any())

    @unittest.skipUnless(find_spec('torch'), 'requires research PyTorch')
    def test_fixed_h_weights_match_original_controls_before_camera(self):
        import torch
        from experiments.E4_67C10_evidence.field import Field, normalize

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(73)
            nets = {f'H_{s}': Field(4).double() for s in content.SEEDS}
            h = torch.randn(13, 30, 52, 4).bfloat16()
            with patch.object(content, 'CHANNELS', {'H': 4}):
                maps = content._maps(nets, {'H': h})
                with self.assertRaises(ValueError):
                    content._maps(nets, {'H': h * np.nan})
            for name, net in nets.items():
                for mode in ('', 'shift_', 'global_'):
                    ref = net.encode(normalize(h), mode+'H').numpy()
                    actual = maps[mode+name].reshape(-1, 16)
                    np.testing.assert_allclose(actual, ref, atol=1.e-12, rtol=0)
            self.assertFalse(np.array_equal(maps['H_1051'], maps['H_2027']))


if __name__ == '__main__':
    unittest.main()
