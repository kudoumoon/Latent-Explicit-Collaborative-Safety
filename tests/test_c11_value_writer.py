"""CPU fixtures for C11-B2. No histories or supervision files are opened."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec('torch'), 'requires research PyTorch')
class TestValueWriter(unittest.TestCase):
    def setUp(self):
        import torch
        from experiments.E4_67C11_value import value_writer
        from experiments.E4_67C10_evidence.write_fit import camera
        self.w = value_writer
        self.t = torch
        self.use = self.w.replacement_mask()
        self.rng = np.random.default_rng(305)
        self.values = self.rng.normal(size=(2, 2, 12, 1560))
        cohort = patch.object(value_writer, 'TRAIN', 2)
        cohort.start()
        self.addCleanup(cohort.stop)
        state = torch.random.fork_rng(devices=[])
        state.__enter__()
        self.addCleanup(state.__exit__, None, None, None)
        torch.manual_seed(47)
        self.rays = camera(*torch.randn(2, 12, 30, 52, 3, dtype=torch.float64))

    def test_training_scale_and_slot_offsets(self):
        self.values[1, 1] *= 20.
        y, scale = self.w.targets(self.values, self.use)
        ref = np.zeros_like(y)
        for i in range(2):
            for slot, use in enumerate(self.use):
                b, d = self.values[i, :, slot]
                x = b[use] + d[use]
                ref[i, slot, use] = x - x.mean()
        self.assertAlmostEqual(scale, np.mean(ref[:, self.use]**2)**.5)
        np.testing.assert_allclose(y*scale, ref, atol=1e-13, rtol=0)
        self.assertTrue(y.min() < 0 < y.max())
        self.values[:, :, ~self.use] = 1.e6
        self.values[:, 1] += np.arange(12)[:, None]
        again, new_scale = self.w.targets(self.values, self.use)
        self.assertAlmostEqual(new_scale, scale)
        np.testing.assert_allclose(again, y, atol=1e-14, rtol=0)

    def test_bad_supervision_stops(self):
        for values, use in [(self.values[:1], self.use), (np.zeros_like(self.values), self.use),
                            (self.values, np.roll(self.use, 1, axis=1))]:
            with self.assertRaises(ValueError):
                self.w.targets(values, use)
        self.values[1, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.w.targets(self.values, self.use)

    def test_feature_controls_and_centring(self):
        torch = self.t
        net = self.w.ValueWriter(4)
        for mode in ('Z', 'H', 'shift_H', 'global_H'):
            x = torch.randn(13, 30, 52, 4).bfloat16()
            # Each packet supplies only the permitted feature for this mode.
            q = self.w.predict(net, (self.rays, {'Z' if mode == 'Z' else 'H': x}), mode)
            with torch.no_grad():
                raw = self.w.Writer.forward(net, self.w.normalize(x), self.rays, mode)
            ref = raw.reshape(12, 1560).numpy()[self.use].reshape(12, -1)
            np.testing.assert_allclose(q[self.use].reshape(12, -1),
                                       ref - ref.mean(1, keepdims=True), atol=1e-13, rtol=0)
            np.testing.assert_array_equal(q[~self.use], 0.)
        with self.assertRaises(ValueError):
            self.w.predict(net, (self.rays, {}), 'unknown')

    def test_training_order_mask_loss_and_replay(self):
        torch = self.t
        seed = 1051
        y = torch.from_numpy(self.w.targets(self.values, self.use)[0])
        samples = [(self.rays, {}), (-self.rays, {})]
        j = np.random.default_rng(seed).permutation(2)[0]
        torch.manual_seed(seed)
        q = self.w.predict(self.w.ValueWriter(1), samples[j], 'ray')
        expected = np.mean((q[self.use] - y[j].numpy()[self.use])**2)
        net, log = self.w.fit(samples, y, 'ray', seed)
        self.assertAlmostEqual(log[0][0], expected, places=13)
        self.assertEqual(np.shape(log), (5, 2))
        self.assertTrue(np.isfinite(log).all())
        self.assertTrue(all(p.dtype == torch.float64 for p in net.parameters()))
        self.assertEqual(net.joint[-1].bias.item(), 0.)
        self.assertGreater(np.max(np.abs(self.w.predict(net, samples[j], 'ray') - q)), 0.)
        y[:, ~self.use] = 100.
        repeated, replay = self.w.fit(samples, y, 'ray', seed)
        self.assertEqual(log, replay)
        for a, b in zip(net.parameters(), repeated.parameters()):
            self.assertTrue(torch.equal(a, b))
