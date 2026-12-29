"""C13-F. Synthetic point tracks and a temporary B1 bank, no benchmark data."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_67C13_applicability import speed as s


class SpeedTests(unittest.TestCase):
    def test_different_timing_and_sign(self):
        a = np.array([[0., 0., 1.], [0., 0., 0.]])
        p = np.array([[.50, 0., .68]])
        v = np.array([[-1., 0., 0.]])
        gap, err = s.predict(a, p, v)
        self.assertLess(gap[0, 0, 0], -err[0])
        self.assertGreater(gap[0, 0, 1], err[0])
        np.testing.assert_array_equal(gap[0, 1], .4-.199)
        np.testing.assert_array_equal(gap, s.predict(a[::-1], p, -v)[0][::-1, ::-1])
        self.assertTrue((err > 0).all())

    def test_start_stop_caps_and_static(self):
        a = np.array([[0., 0., 1.], [0., 0., 0.]])
        p = np.array([[.10, -.42, 0.]])
        zero = np.zeros_like(p)
        gap, _ = s.predict(a, p, zero)
        np.testing.assert_allclose(gap, np.hypot(.1, .12)-.199, atol=1e-15)
        p[:] = [0., .42, .30]
        gap, _ = s.predict(a, p, np.array([[0., 0., -.6]]))
        np.testing.assert_allclose(gap[1, 0], .12-.199, atol=1e-15)
        np.testing.assert_allclose(gap[1, 1], np.hypot(.3, .12)-.199, atol=1e-15)
        p[:] = [.199, 0., .625]
        np.testing.assert_array_equal(s.predict(a, p, zero)[0][0], 0.)

    def test_segment_interior_not_node_sampling(self):
        a = np.array([[0., 0., 1.]])
        p = np.array([[0., 0., .5*(s.Q[0, 40]+s.Q[0, 41])-.2*(40.5/120)]])
        v = np.array([[0., 0., .2]])
        gap, _ = s.predict(a, p, v)
        self.assertGreater(np.min(abs(p[0, 2]+s.T*.2-s.Q[0])), .004)
        self.assertAlmostEqual(gap[0, 0, 0], -.199, places=14)

    def test_interpolation_bound_and_pruning(self):
        rng = np.random.default_rng(86713)
        a = rng.uniform(-1., 1., (6, 3))
        p = rng.uniform(-.7, .7, (17, 3))
        v = rng.uniform(-1., 1., p.shape)
        v[:, 1] = a[:, 1] = 0.
        v[0] = 0.
        gap, err = s.predict(a, p, v)
        np.testing.assert_allclose(err, np.pi*np.linalg.norm(a, axis=1)/(8*120**2), atol=1e-12)
        # Independent dense samples of the smooth clock, no broad phase.
        t = np.linspace(0., 1., 16385)
        for i, action in enumerate(a):
            speed = np.linalg.norm(v, axis=1).max()+1.5*np.linalg.norm(action)
            for j, velocity in enumerate((v, -v)):
                for k, sign in enumerate((1, -1)):
                    q = t + sign*np.sin(np.pi*t)**2/(2*np.pi)
                    x = p[:, 0, None]+t*velocity[:, 0, None]-q*action[0]
                    z = p[:, 2, None]+t*velocity[:, 2, None]-q*action[2]
                    y = p[:, 1, None]-np.clip(p[:, 1, None], -.30, .30)
                    dense = min(.40, np.sqrt((x*x+y*y+z*z).min()))-.199
                    self.assertLessEqual(gap[i, j, k]-dense, err[i])
                    self.assertLessEqual(dense-gap[i, j, k], err[i]+speed/32768)

    def test_invalid_motion(self):
        for v in (np.array([[0., 1., 0.]]), np.array([[0., 0., np.nan]])):
            with self.assertRaises(ValueError):
                s.predict(np.zeros((1, 3)), np.zeros_like(v), v)

    def test_seal_counts_missing_and_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp)
            (bank/'points').mkdir()
            out = bank/'out'
            out.mkdir()
            a = np.zeros((34, 3))
            a[:, 2] = np.arange(34)/20
            features = dict.fromkeys((*s.content.BLOCKS, *s.motion.BLOCKS), np.zeros(1))
            np.savez(bank/'231.npz', actions=a, **features)
            pts = dict.fromkeys(s.POINTS, np.zeros(4800))
            support = np.zeros(4800, np.uint8)
            support[:3] = [2, 1, 4]
            pts.update(known=support >= 2, ambiguous=np.arange(4800) == 2,
                       in_scope=support > 0, support=support, xyz=np.zeros((4800, 3)),
                       velocity=np.zeros((4800, 3)))
            pts['xyz'][:, 2] = 8.
            np.savez(bank/'points/231.npz', **pts)
            pts['ambiguous'][0] = True
            np.savez(bank/'points/232.npz', **pts)
            for key in s.KEYS[232:]:
                (bank/(key+'.npz')).hardlink_to(bank/'231.npz')
                if key != '232':
                    (bank/'points'/(key+'.npz')).hardlink_to(bank/'points/232.npz')
            records = dict.fromkeys(s.KEYS, [s.digest(bank/'231.npz'), s.digest(bank/'points/232.npz')])
            records['231'] = [records['232'][0], s.digest(bank/'points/231.npz')]
            (bank/'exit').write_text('0')
            pin = s.dump(bank/'done.json', dict(pins=s.PINS, writer=s.B4, records=records))
            with self.assertRaises(ValueError):
                s.main(out, bank, 'wrong')
            s.main(out, bank, pin)
            d = json.loads((out/'done.json').read_bytes())
            self.assertEqual(d, dict(data=s.digest(out/'data.npz'), bank=pin))
            with np.load(out/'data.npz', allow_pickle=False) as data:
                self.assertEqual(data['gap'].shape, (90, 34, 2, 2))
                self.assertEqual(data['err'].shape, (90, 34))
                np.testing.assert_array_equal(data['count'], np.arange(90) == 0)
                np.testing.assert_array_equal(data['missing'], np.arange(90) > 0)
                np.testing.assert_array_equal(data['gap'], .40-.199)
            for bad in (['bad', records['231'][1]], [records['231'][0], 'bad']):
                with self.assertRaises(ValueError):
                    s.read(bank, '231', bad)
